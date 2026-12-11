import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from constants import FLIGHT_HEIGHT, SPEED, COLOR_RANGES

MAP_PATH = Path(__file__).resolve().with_name('markers.yaml')
WHITE = (255, 255, 255)

LED_COLORS = {
    'orange': (255, 80, 0),
    'burgundy': (128, 0, 32),
    'blue': (0, 0, 255),
    'pink': (255, 20, 130),
    'cyan': (0, 200, 255)
}

# Контур логотипа с рисунка задания.
TEMPLATE = np.array([
    (9, 118), (0, 289), (58, 351), (8, 405), (14, 531),
    (72, 622), (203, 487), (442, 698), (605, 693), (727, 560),
    (497, 344), (690, 129), (559, 2), (395, 0), (194, 212), (47, 87),
], dtype=np.int32).reshape(-1, 1, 2)


def detect_objects(img):
    # Ищем контуры нужного цвета и формы.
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
        else:  # HSV-диапазон через 179/0
            mask = cv2.inRange(hsv, np.array(lower), np.array([179, *upper[1:]]))
            mask |= cv2.inRange(hsv, np.array([0, *lower[1:]]), np.array(upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            if bx <= 1 or by <= 1 or bx + bw >= w - 1 or by + bh >= h - 1:
                continue
            hull = cv2.contourArea(cv2.convexHull(contour))
            if not hull or not 0.60 <= area / hull <= 0.88:
                continue
            if cv2.matchShapes(contour, TEMPLATE, cv2.CONTOURS_MATCH_I1, 0) > 0.20:
                continue
            m = cv2.moments(contour)
            if m['m00']:
                found.append((color, contour, m['m10'] / m['m00'], m['m01'] / m['m00']))
    return found


def project_objects(found, info, tf, floor_z):
    # Переводим центры из пикселей в метры на общей плоскости маркеров.
    q, p = tf.rotation, tf.translation
    axis = np.array([q.x, q.y, q.z])
    K = np.array(info.k, dtype=float).reshape(3, 3)
    D = np.array(info.d, dtype=float)
    objects_in_frame = []
    for color, contour, cx, cy in found:
        pixel = np.array([[[cx, cy]]], dtype=float)
        if info.distortion_model == 'equidistant':
            u, v = cv2.fisheye.undistortPoints(pixel, K, D.reshape(-1, 1))[0, 0]
        else:
            u, v = cv2.undistortPoints(pixel, K, D)[0, 0]
        ray = np.array([u, v, 1.0])
        ray = ray + 2 * np.cross(axis, np.cross(axis, ray) + q.w * ray)
        if not np.isfinite(ray).all() or ray[2] >= -0.05:
            continue
        t = (floor_z - p.z) / ray[2]
        if t <= 0 or not np.isfinite(t):
            continue
        x, y = float(p.x + t * ray[0]), float(p.y + t * ray[1])
        if math.isfinite(x) and math.isfinite(y):
            objects_in_frame.append((color, contour, x, y))
    return objects_in_frame


def create_report(objects, flight_time_s):
    report = {
        'objects_count': len(objects),
        'objects': objects,
        'flight_time_s': flight_time_s,
    }
    text = json.dumps(report, indent=4, ensure_ascii=False, allow_nan=False)
    Path('report.json').write_text(text, encoding='utf-8')
    print(text)


def run_mission():
    from clover2 import Clover2
    from cv_bridge import CvBridge
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener

    map_path = MAP_PATH if MAP_PATH.exists() else Path('/home/pi/compet/markers.yaml')
    map_data = yaml.safe_load(map_path.read_text(encoding='utf-8'))
    markers = map_data.get('markers', map_data) if isinstance(map_data, dict) else map_data
    if not isinstance(markers, list) or not markers:
        raise ValueError(f'В {map_path} нужен непустой список маркеров')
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

    drone = Clover2()
    camera = drone.camera()
    led = drone.led()
    bridge = CvBridge()
    node = Node('mission_tf')
    tf_buffer = Buffer()
    listener = TransformListener(tf_buffer, node, spin_thread=True)
    time.sleep(1)
    info = camera.get_camera_info()
    home = drone.get_position('map')
    if not all(math.isfinite(v) for v in (home.x, home.y, home.z)):
        raise RuntimeError('Нет локализации в map')
    if not (min_x - 0.08 <= home.x <= max_x + 0.08 and min_y - 0.08 <= home.y <= max_y + 0.08):
        raise RuntimeError('Точка взлёта вне прямоугольника маркеров')
    if not all(math.isfinite(v) and v > 0 for v in (info.k[0], info.k[4])):
        raise RuntimeError('Камера не откалибрована')

    def read_frame():
        msg = camera.get_image_msg()
        img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        if img.shape[:2] != (info.height, info.width):
            raise RuntimeError('Размер кадра отличается от калибровки камеры')
        stamp = Time.from_msg(msg.header.stamp)
        if not msg.header.frame_id or stamp.nanoseconds == 0:
            raise RuntimeError('У кадра нет оптической системы координат или метки времени')
        tf = tf_buffer.lookup_transform(
            'map', msg.header.frame_id, stamp, timeout=Duration(seconds=2)
        ).transform
        return img, tf

    def capture():
        img, tf = read_frame()
        detected = project_objects(detect_objects(img), info, tf, floor_z)
        return img, [
            item for item in detected if min_x <= item[2] <= max_x and min_y <= item[3] <= max_y
        ]

    def fly(x, y):
        drone.navigate_wait(
            frame_id='map', x=x, y=y, z=flight_z, yaw=float('nan'), speed=SPEED
        )
        time.sleep(0.5)
        p = drone.get_position('map')
        if not (math.hypot(p.x - x, p.y - y) <= 0.20 and abs(p.z - flight_z) <= 0.15):
            raise RuntimeError('Коптер не достиг точки')

    def already_found(x, y):
        return any(
            math.hypot(x - item['x'], y - item['y']) < 0.16
            for item in objects
        )

    read_frame()
    objects = []
    led.solid_color(*WHITE)
    start_time = time.monotonic()
    try:
        fly(home.x, home.y)
        for marker_id, target_x, target_y in waypoints:
            print(f'Лечу к маркеру ID {marker_id} -> ({target_x}, {target_y}, {flight_z})')
            fly(target_x, target_y)
            _, detected = capture()

            for color, _, x, y in detected:
                if already_found(x, y):
                    continue

                fly(x, y)
                img, checked = capture()
                nearest = min(
                    (item for item in checked if item[0] == color),
                    key=lambda item: math.hypot(item[2] - x, item[3] - y),
                    default=None,
                )
                if nearest is None or math.hypot(nearest[2] - x, nearest[3] - y) >= 0.20:
                    continue
                _, contour, x, y = nearest
                if already_found(x, y):
                    continue

                led.solid_color(*LED_COLORS[color])
                try:
                    time.sleep(3.2)
                finally:
                    led.solid_color(*WHITE)

                object_id = len(objects) + 1
                image_name = f'object_{object_id}.jpg'
                photo = img.copy()
                cv2.drawContours(photo, [contour], -1, (0, 255, 0), 2)
                if not cv2.imwrite(image_name, photo):
                    raise IOError(f'Не удалось сохранить {image_name}')
                objects.append({'id': object_id, 'color': color,
                                'x': round(x, 3), 'y': round(y, 3), 'image': image_name})

        fly(home.x, home.y)
    finally:
        try:
            drone.land()
            deadline = time.monotonic() + 35
            while drone.is_armed():
                if time.monotonic() > deadline:
                    raise RuntimeError('Посадка не подтверждена')
                time.sleep(0.2)
        finally:
            flight_time_s = int(round(time.monotonic() - start_time))
            try:
                led.clear()
            finally:
                create_report(objects, flight_time_s)


if __name__ == '__main__':
    import rclpy

    try:
        run_mission()
    finally:
        rclpy.try_shutdown()
