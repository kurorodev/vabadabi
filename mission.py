import json
import math
import time
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import yaml
from constants import FLIGHT_HEIGHT, SPEED, COLOR_RANGES

ROOT = Path(__file__).resolve().parent
MAP_PATH = ROOT / 'markers.yaml'
LED_COLORS = {
    'orange': (255, 80, 0), 'burgundy': (128, 0, 32),
    'blue': (0, 0, 255), 'pink': (255, 20, 130),
    'cyan': (0, 200, 255)
}
WHITE = (255, 255, 255)
DEDUP_DISTANCE = 0.16
REACQUIRE_DISTANCE = 0.30
CENTER_TOLERANCE = 0.08
HOVER_TIME = 3.2
# Эталон логотипа с рисунка задания.
TEMPLATE = np.array([
    (9, 118), (0, 289), (58, 351), (8, 405), (14, 531), (72, 622),
    (203, 487), (442, 698), (605, 693), (727, 560), (497, 344), (690, 129),
    (559, 2), (395, 0), (194, 212), (47, 87),
], dtype=np.int32).reshape(-1, 1, 2)


def detect_objects(img):
    """Найти логотипы всех заданных цветов и их центры на кадре."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    found = []
    h, w = img.shape[:2]
    kernel = np.ones((3, 3), dtype=np.uint8)
    min_area = 250 * w * h / (640 * 480)
    for color, (lower, upper) in COLOR_RANGES.items():
        if color not in LED_COLORS:
            continue
        if lower[0] <= upper[0]:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        else:  # Красные оттенки могут переходить через H=179.
            mask = cv2.inRange(hsv, np.array(lower), np.array([179, *upper[1:]]))
            mask |= cv2.inRange(hsv, np.array([0, *lower[1:]]), np.array(upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, cw, ch = cv2.boundingRect(contour)
            if x <= 2 or y <= 2 or x + cw >= w - 2 or y + ch >= h - 2:
                continue  # Фигура должна целиком попадать в кадр.
            hull = cv2.contourArea(cv2.convexHull(contour))
            if not hull or not 0.60 <= area / hull <= 0.88:
                continue
            score = cv2.matchShapes(contour, TEMPLATE, cv2.CONTOURS_MATCH_I1, 0)
            if score > 0.20:
                continue
            m = cv2.moments(contour)
            if m['m00']:
                cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
                found.append((color, contour, cx, cy))
    return found


def get_xy(cx, cy, info, transform, floor_z):
    """Перевод центра из пикселей в map на известной плоскости Z."""
    K = np.array(info.k, dtype=float).reshape(3, 3)
    D = np.array(info.d, dtype=float)
    pixel = np.array([[[cx, cy]]], dtype=float)
    if info.distortion_model == 'equidistant':
        u, v = cv2.fisheye.undistortPoints(pixel, K, D.reshape(-1, 1))[0, 0]
    else:
        u, v = cv2.undistortPoints(pixel, K, D)[0, 0]
    q = transform.rotation
    # Поворот луча из системы камеры в map через кватернион TF.
    a = np.array([q.x, q.y, q.z], dtype=float)
    ray = np.array([u, v, 1.0])
    ray = ray + 2 * np.cross(a, np.cross(a, ray) + q.w * ray)
    o = transform.translation
    if not np.isfinite(ray).all() or ray[2] >= -0.05:
        raise RuntimeError('Проверь TF оптической камеры')
    t = (floor_z - o.z) / ray[2]
    if not math.isfinite(t) or t <= 0 or not math.isfinite(o.x) or not math.isfinite(o.y):
        raise RuntimeError('Некорректная высота камеры')
    return float(o.x + t * ray[0]), float(o.y + t * ray[1])


def save_report(objects, flight_time_s):
    report = {'objects_count': len(objects), 'objects': objects,
              'flight_time_s': flight_time_s}
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (ROOT / 'report.json').write_text(text, encoding='utf-8')
    print(text)


def run_mission():
    from clover2 import Clover2
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.duration import Duration
    from tf2_ros import Buffer, TransformListener

    map_data = yaml.safe_load(MAP_PATH.read_text(encoding='utf-8'))
    markers = map_data.get('markers', map_data) if isinstance(map_data, dict) else map_data
    if not isinstance(markers, list) or not markers:
        raise ValueError(f'В {MAP_PATH} нужен непустой список маркеров')
    if not math.isclose(FLIGHT_HEIGHT, 1.0):
        raise ValueError('Установи FLIGHT_HEIGHT = 1.0 в constants.py')
    if not math.isfinite(SPEED) or SPEED <= 0:
        raise ValueError('SPEED должен быть положительным числом')
    waypoints = []
    floor_z = math.inf
    for marker in markers:
        pose = marker.get('pose', {})
        x, y, z = (float(pose.get(axis, 0.0)) for axis in ('x', 'y', 'z'))
        if not all(math.isfinite(v) for v in (x, y, z)):
            raise ValueError('Координаты маркеров должны быть конечными числами')
        waypoints.append((marker['id'], x, y))
        floor_z = min(floor_z, z)
    flight_z = floor_z + FLIGHT_HEIGHT
    xs = [x for _, x, _ in waypoints]
    ys = [y for _, _, y in waypoints]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    def in_field(x, y, margin=0.0):
        return min_x - margin <= x <= max_x + margin and min_y - margin <= y <= max_y + margin

    def within_field(x, y):
        return min(max(x, min_x), max_x), min(max(y, min_y), max_y)

    drone = Clover2()
    camera = drone.camera()
    led = drone.led()
    # TF нужен только для функции get_xy: положение камеры в момент снимка.
    node = Node('mission_camera_tf')
    tf_buffer = Buffer()
    listener = TransformListener(tf_buffer, node, spin_thread=True)
    bridge = CvBridge()
    time.sleep(1)
    info = camera.get_camera_info()
    home = drone.get_position('map')
    if not all(math.isfinite(v) for v in (home.x, home.y, home.z)):
        raise RuntimeError('Нет локализации в map')
    if not in_field(home.x, home.y, CENTER_TOLERANCE):
        raise RuntimeError('Точка взлёта вне границ карты маркеров')
    if not all(math.isfinite(v) and v > 0 for v in (info.k[0], info.k[4])):
        raise RuntimeError('Камера не откалибрована')

    last_stamp = -1

    def read_frame():
        nonlocal last_stamp
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            msg = camera.get_image_msg()
            stamp = Time.from_msg(msg.header.stamp)
            if stamp.nanoseconds > max(last_stamp, 0) and msg.header.frame_id:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError('Камера не выдаёт новые кадры с меткой времени')
        img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        if img.shape[:2] != (info.height, info.width):
            raise RuntimeError('Размер кадра отличается от калибровки')
        tf = tf_buffer.lookup_transform(
            'map', msg.header.frame_id, stamp, timeout=Duration(seconds=2)
        ).transform
        last_stamp = stamp.nanoseconds
        return img, tf

    def capture():
        img, tf = read_frame()
        result = []
        for color, contour, cx, cy in detect_objects(img):
            x, y = get_xy(cx, cy, info, tf, floor_z)
            if in_field(x, y, REACQUIRE_DISTANCE):
                result.append((color, contour, x, y))
        return img, tf.translation, result

    def already_found(x, y):
        return any(
            math.hypot(x - item['x'], y - item['y']) < DEDUP_DISTANCE
            for item in objects
        )

    def fly(x, y):
        drone.navigate_wait(frame_id='map', x=float(x), y=float(y), z=flight_z,
                            yaw=float('nan'), speed=SPEED)
        time.sleep(0.6)
        p = drone.get_position('map')
        if not (math.hypot(p.x - x, p.y - y) <= 0.20 and abs(p.z - flight_z) <= 0.15):
            raise RuntimeError('Коптер не достиг точки')
        return p

    def center_on(color, x, y):
        target_x, target_y = within_field(x, y)
        for _ in range(4):
            position = fly(target_x, target_y)
            img, origin, candidates = capture()
            nearest = min(
                (candidate for candidate in candidates if candidate[0] == color),
                key=lambda candidate: math.hypot(candidate[2] - x, candidate[3] - y),
                default=None,
            )
            if nearest is None or math.hypot(nearest[2] - x, nearest[3] - y) > REACQUIRE_DISTANCE:
                return None
            _, contour, x, y = nearest
            dx, dy = x - origin.x, y - origin.y
            if math.hypot(dx, dy) <= CENTER_TOLERANCE:
                if in_field(x, y, CENTER_TOLERANCE):
                    return img, contour, x, y
                return None
            # Почти вертикальный луч слабо зависит от высоты подставки.
            # Смещаем корпус с учётом положения камеры и не перелетаем при высокой опоре.
            target_x, target_y = within_field(position.x + 0.65 * dx, position.y + 0.65 * dy)
        return None

    # Проверяем калибровку, размер кадра и TF до первой команды полёта.
    read_frame()
    objects = []
    led.solid_color(*WHITE)
    start = time.monotonic()
    try:
        fly(home.x, home.y)  # Взлёт.
        for marker_id, target_x, target_y in waypoints:
            print(f'Лечу к маркеру ID {marker_id} -> ({target_x}, {target_y}, {flight_z})')
            fly(target_x, target_y)
            _, _, detected = capture()
            for color, _, x, y in detected:
                if already_found(x, y):
                    continue
                centered = center_on(color, x, y)
                if centered is None:
                    continue
                img, contour, x, y = centered
                if already_found(x, y):
                    continue
                object_id = len(objects) + 1
                name = f'object_{object_id}.jpg'
                led.solid_color(*LED_COLORS[color])
                try:
                    time.sleep(HOVER_TIME)
                finally:
                    led.solid_color(*WHITE)
                photo = img.copy()
                cv2.drawContours(photo, [contour], -1, (0, 255, 0), 2)
                if not cv2.imwrite(str(ROOT / name), photo):
                    raise IOError(f'Не удалось сохранить {name}')
                objects.append({'id': object_id, 'color': color,
                                'x': round(x, 3), 'y': round(y, 3), 'image': name})
                print(f'Найден {color}: {x:.2f}, {y:.2f}')
        fly(home.x, home.y)  # Возвращение.
    finally:
        try:
            drone.land()
            deadline = time.monotonic() + 35
            while drone.is_armed():
                if time.monotonic() > deadline:
                    raise RuntimeError('Посадка не подтверждена, нужен пилот')
                time.sleep(0.2)
        finally:
            flight_time_s = int(round(time.monotonic() - start))
            try:
                led.clear()
            finally:
                save_report(objects, flight_time_s)


def main():
    import rclpy

    try:
        run_mission()
    finally:
        rclpy.try_shutdown()


def cli():
    parser = ArgumentParser(description='Мониторинг полигона на Clover2')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fly', action='store_true', help='выполнить миссию')
    mode.add_argument('--check', action='store_true', help='проверить кадр с камеры')
    mode.add_argument('--image', type=Path, help='проверить распознавание на файле')
    args = parser.parse_args()
    if args.fly:
        main()
        return
    if not args.check and args.image is None:
        parser.print_help()
        return
    if args.image is None:
        import rclpy
        from clover2 import Clover2

        try:
            img = Clover2().camera().get_image()
        finally:
            rclpy.try_shutdown()
    else:
        img = cv2.imread(str(args.image))
    if img is None:
        raise RuntimeError('Не удалось прочитать изображение')
    detections = detect_objects(img)
    print(f'Найдено фигур: {len(detections)}')
    for color, contour, cx, cy in detections:
        print(color, round(cx, 1), round(cy, 1))
        cv2.drawContours(img, [contour], -1, (0, 255, 0), 2)
    if not cv2.imwrite(str(ROOT / 'check.jpg'), img):
        raise IOError('Не удалось сохранить check.jpg')


if __name__ == '__main__':
    cli()
