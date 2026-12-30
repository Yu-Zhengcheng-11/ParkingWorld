
import cv2
import numpy as np
from shapely.geometry import Polygon, LinearRing
from shapely.geometry.polygon import orient


class ObstacleExtractor:
    def __init__(self):
        self.occ_img = None
        self.binary_image = None
        self.polygons = None



    def remove_small_black_spots(self, img, area_threshold=50):

        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 确保图像是二值化的
        _, binary_img = cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY_INV)

        # 连通组件分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_img, connectivity=8)

        # 创建一个与原图大小相同的空白图像
        result_img = np.ones_like(binary_img) * 255  # 初始化为白色背景

        # 遍历每个连通区域
        for i in range(1, num_labels):  # 跳过背景标签 (0)
            if stats[i, cv2.CC_STAT_AREA] >= area_threshold:
                # 将符合条件的区域复制到结果图像中
                result_img[labels == i] = 0  # 黑色前景

        # 如果需要将剩余的小区域连接成闭合多边形
        contours, _ = cv2.findContours(result_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        closed_polygon_img = np.ones_like(binary_img) * 255  # 初始化为白色背景
        cv2.drawContours(closed_polygon_img, contours, -1, color=0, thickness=cv2.FILLED)
        self.binary_image = result_img



    def binarize_image(self, threshold=127):
        """Convert the grayscale image to a binary image where black represents obstacles."""
        _, binary = cv2.threshold(self.occ_img, threshold, 255, cv2.THRESH_BINARY_INV)
        return binary

    def interpolate_points(self, points, num_interpolated_points):
        """
        在给定点之间进行插值，增加点的数量。

        :param points: 原始点列表 [(x1, y1), (x2, y2), ...]
        :param num_interpolated_points: 每两个点之间插入的点数
        :return: 插值后的新点列表
        """
        interpolated_points = []

        for i in range(len(points)):
            # 获取当前点和下一个点（循环回到起点）
            current_point = points[i]
            next_point = points[(i + 1) % len(points)]

            # 将当前点添加到结果中
            interpolated_points.append(current_point)

            # 计算插值点
            for j in range(1, num_interpolated_points + 1):
                t = j / (num_interpolated_points + 1)
                x = current_point[0] + t * (next_point[0] - current_point[0])
                y = current_point[1] + t * (next_point[1] - current_point[1])
                interpolated_points.append((x, y))

        return interpolated_points

    def extract_polygons(self):
        """Find contours in the binary image and convert them to Shapely Polygon objects."""
        contours, _ = cv2.findContours(self.binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons = []

        for contour in contours:
            points = [tuple(point[0]) for point in contour]
            if len(points) >= 3:
                polygon = Polygon(points)
                polygon = orient(polygon, sign=1.0)  # Ensure correct polygon orientation
                linearring = polygon.exterior
                polygons.append(linearring)
                # interpolated_points = self.interpolate_points(list(linearring.coords), num_interpolated_points=10)
                # polygons.append(LinearRing(interpolated_points))

        return polygons

    def draw_polygons(self, color=(0, 0, 255), thickness=2):
        """Draw extracted polygons on a blank canvas."""
        canvas_size = (self.occ_img.shape[0], self.occ_img.shape[1], 3)
        polygon_canvas = np.ones(canvas_size, dtype=np.uint8) * 255

        for polygon in self.polygons:
        # polygon = self.polygons[0]
            exterior_coords = np.array(polygon.coords, dtype=np.int32)
            # cv2.polylines(polygon_canvas, [exterior_coords], isClosed=True, color=color, thickness=thickness)
            cv2.fillPoly(polygon_canvas, [exterior_coords], color=color)

        return polygon_canvas

    def display_canvas(self, canvas, window_name="Obstacles"):
        """Display the canvas with drawn polygons."""
        cv2.imshow(window_name, canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def get_polygons(self):
        """Return the list of Shapely Polygon objects."""
        return self.polygons

    def run(self):
        self.binary_image = self.binarize_image()
        self.remove_small_black_spots(self.binary_image)
        self.polygons = self.extract_polygons() #return linearring
        return self.polygons


# Usage
if __name__ == "__main__":
    image_path = "/path/to/ParkingWorld/CyberRock_IVFC-rl_rewrite/image_resized1.jpg"
    extractor = ObstacleExtractor(image_path)

    # Draw polygons on a blank canvas
    canvas = extractor.draw_polygons()

    # Display the canvas
    extractor.display_canvas(canvas)

    # Print extracted polygons
    polygons = extractor.get_polygons()
    print(polygons)
