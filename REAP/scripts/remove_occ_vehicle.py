import cv2
import os

PATH = "/path/to/ParkingWorld/expert_dataset/"
PROCESS_TAG = "train"

def dia_image(img, dia_kernel=7):
    # 2. 反转图像（使黑色区域变为白色，便于膨胀）
    img_inv = 255 - img
    # 3. 设置膨胀核（可以调整核大小）
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dia_kernel, dia_kernel))  # 例如 5x5 矩形结构
    dilated = cv2.dilate(img_inv, kernel, iterations=1)
    result = 255 - dilated

    return result


if __name__ == "__main__":
    SUB_PATH = os.path.join(PATH, PROCESS_TAG)
    task_tag = os.listdir(SUB_PATH)

    for task in task_tag:
        print(task)
        OCC_PATH_OLD = os.path.join(SUB_PATH, task, "occ_old2")
        OCC_PATH_NEW = os.path.join(SUB_PATH, task, "occ")
        os.rename(OCC_PATH_NEW, OCC_PATH_OLD)
        os.makedirs(OCC_PATH_NEW, exist_ok=True)

        img_name_tag = os.listdir(OCC_PATH_OLD)

        for img_name_item in img_name_tag:
            img_path = os.path.join(OCC_PATH_OLD, img_name_item)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            # x_min, y_min, x_max, y_max = 180, 180, 273, 221
            # img[y_min:y_max, x_min:x_max] = 255

            img = dia_image(img)

            cv2.imwrite(os.path.join(OCC_PATH_NEW, img_name_item), img)

            # cv2.imshow("Original", img)
            # cv2.waitKey(0)

