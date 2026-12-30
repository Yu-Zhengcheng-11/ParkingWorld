import shutil
import sys

import tqdm

sys.path.append("..")
sys.path.append(".")

import os
import cv2


def revise(img):
    im = img

    _, img_binary = cv2.threshold(im, 240, 255, cv2.THRESH_BINARY_INV)
    num_labels, labels = cv2.connectedComponents(img_binary)

    im_list = []
    for target_region in range(1, num_labels):

        mask_img = np.zeros_like(im)
        if target_region != 0:
            mask_img[labels == target_region] = 255
        else:
            mask_img[:] = 0

        output_img = im.copy()
        output_img[mask_img == 0] = 255
        im_list.append(output_img)

    return im_list



def get_list_file(parent_dir, tag):
    ret_list = []
    sub_dir = os.listdir(parent_dir)
    for sub_item in sub_dir:
        sub_sub_dir = os.path.join(parent_dir, sub_item, tag)
        file_name_list = os.listdir(sub_sub_dir)
        ret_list.extend([os.path.join(parent_dir, sub_item, tag, item) for item in file_name_list])
    return ret_list

def save_file(source_file_list, target_dir, use_target=False):
    index = 0
    for item in tqdm.tqdm(source_file_list):
        im = cv2.imread(item, cv2.IMREAD_GRAYSCALE)
        if use_target:
            im_list = revise(im)
        else:
            im_list = [im]
        for im in im_list:
            cv2.imwrite(os.path.join(target_dir, str(index).zfill(6) + ".png"), im)
            index += 1


if __name__=="__main__":
    SURROUND_DATA_DIR = os.path.join(PARENT_PROJECT_DIR, "surround2bev_data")
    AUTO_ENCODER_DATA_DIR = os.path.join(PARENT_PROJECT_DIR, "autoencoder_data")

    source_train_dir = os.path.join(SURROUND_DATA_DIR, "train")
    source_val_dir = os.path.join(SURROUND_DATA_DIR, "val")

    tag_list = ["occ", "psd", "target"]

    for tag in tag_list:
        target_train_dir = os.path.join(AUTO_ENCODER_DATA_DIR, tag, "train")
        target_val_dir = os.path.join(AUTO_ENCODER_DATA_DIR, tag, "val")

        use_target = False
        if tag == "target":
            tag = "psd"
            use_target = True

        source_file_train = get_list_file(source_train_dir, tag)
        source_file_val = get_list_file(source_val_dir, tag)

        os.makedirs(target_train_dir, exist_ok=True)
        os.makedirs(target_val_dir, exist_ok=True)

        save_file(source_file_train, target_train_dir, use_target)
        save_file(source_file_val, target_val_dir, use_target)
