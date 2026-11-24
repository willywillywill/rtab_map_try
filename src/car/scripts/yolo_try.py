#!/opt/yolo_env/bin/python3

# ============================================================
# PyTorch / YOLO
# ============================================================
import ncnn
import torch
from ultralytics import YOLO


# ============================================================
# Python
# ============================================================

import json
import traceback

import cv2
import numpy as np


# ============================================================
# ROS
# ============================================================
import struct
import rospy
import message_filters
import rospkg
from sensor_msgs.msg import Image, CameraInfo, CompressedImage
from std_msgs.msg import String

from cv_bridge import CvBridge, CvBridgeError


class YoloSegNode:
    def __init__(self):
        rospy.init_node("yolo_node", anonymous=False)
        
        self.conf_threshold = rospy.get_param("~conf_threshold", 0.5)
        self.processing = False
        self.frame_count = 0
        self.inference_every_n_frames = rospy.get_param(
            "~inference_every_n_frames",
            1
        )
        # RGB
        self.image_topic = rospy.get_param(
            "~image_topic",
            "/camera/color/image_raw"
        )

        # YOLO model
        self.model_path = rospy.get_param(
            "~model",
            "/ros_ws/src/car/models/yolo26n_ncnn_model"
        )

        self.model = YOLO(self.model_path)
        self.bridge = CvBridge()

        self.filtered_rgb_pub = rospy.Publisher(
            "/camera/color/image_filtered", 
            Image,
            queue_size=1
            )


        # 修改：使用 message_filters 同步訂閱 RGB 與 Depth
        self.rgb_sub = message_filters.Subscriber(self.image_topic, Image)
        
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub], 
            queue_size=5, 
            slop=0.05
        )
        self.sync.registerCallback(self.image_callback)


        self.dynamic_classes = rospy.get_param(
            "~dynamic_classes",
            [
                "person",
                "bicycle",
                "car",
                "motorcycle",
                "bus",
                "truck",
                "dog"
            ]
        )

    def numpy_to_ros_image(
        self,
        image,
        header,
        encoding
    ):

        image = np.ascontiguousarray(
            image,
            dtype=np.uint8
        )

        ros_msg = Image()

        ros_msg.header = header

        ros_msg.height = image.shape[0]
        ros_msg.width = image.shape[1]

        ros_msg.encoding = encoding

        ros_msg.is_bigendian = 0

        # RGB / BGR
        if len(image.shape) == 3:

            channels = image.shape[2]

        # mono
        else:

            channels = 1

        ros_msg.step = (
            image.shape[1]
            * channels
        )

        ros_msg.data = image.tobytes()

        return ros_msg

    @torch.no_grad()
    def image_callback(self, rgb_msg):
        if self.processing:
            return

        self.frame_count += 1
        if self.frame_count % self.inference_every_n_frames != 0:
            return

        self.processing = True

        try:
            # 1. 轉為 OpenCV 格式
            cv_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")

            h, w = cv_image.shape[:2]

            # 2. YOLO 推論
            results = self.model.predict(
                cv_image,
                conf=self.conf_threshold,
                verbose=False
            )[0]

            combined_mask = np.zeros((h, w), dtype=np.uint8)

            # 3. 處理分割遮罩 (Segmentation Mask)
            if results.boxes is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                classes = results.boxes.cls.cpu().numpy()
                confidences = results.boxes.conf.cpu().numpy()

                names = self.model.names

                for box, cls_id, confidence in zip(
                    boxes,
                    classes,
                    confidences
                ):

                    class_name = names.get(int(cls_id), "")

                    # 只處理動態物件
                    if class_name not in self.dynamic_classes:
                        continue

                    # YOLO BOX
                    x1, y1, x2, y2 = box.astype(int)

                    # 確保座標不超出影像
                    x1 = max(0, min(x1, w - 1))
                    y1 = max(0, min(y1, h - 1))
                    x2 = max(0, min(x2, w - 1))
                    y2 = max(0, min(y2, h - 1))

                    # ====================================================
                    # 整個 Bounding Box 填滿
                    # ====================================================

                    combined_mask[y1:y2, x1:x2] = 255

            
            dynamic_area = combined_mask > 0

            # 5. 過濾動態區域 (塗黑)
            filtered_rgb = cv_image.copy()

            filtered_rgb[dynamic_area] = 0

            # 6. 發布 RGB 圖像 (未壓縮 Image 格式)
            filtered_rgb = np.ascontiguousarray(filtered_rgb, dtype=np.uint8)
            
            # 若通道數不為 3，強制轉為 BGR
            if len(filtered_rgb.shape) == 2:
                filtered_rgb = cv2.cvtColor(filtered_rgb, cv2.COLOR_GRAY2BGR)
            elif filtered_rgb.shape[2] == 4:
                filtered_rgb = cv2.cvtColor(filtered_rgb, cv2.COLOR_BGRA2BGR)

            out_rgb_msg = self.numpy_to_ros_image(filtered_rgb, rgb_msg.header, "bgr8")
            out_rgb_msg.header = rgb_msg.header
            self.filtered_rgb_pub.publish(out_rgb_msg)


        except Exception as e:
            rospy.logerr("YOLO Segmentation Error: %s", str(e))
            rospy.logerr(traceback.format_exc())

        finally:
            self.processing = False

if __name__ == "__main__":
    try:
        node = YoloSegNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass