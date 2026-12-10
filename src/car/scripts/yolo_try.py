#!/opt/yolo_env/bin/python3

# ============================================================
# PyTorch / YOLO
# ============================================================
import ncnn
import torch
from ultralytics import YOLO
"""
if ncnn error
sudo chown ubuntu:ubuntu /opt/yolo_env
sudo chown ubuntu:ubuntu /opt/yolo_env/lib/python3.8/site-packages
/opt/yolo_env/bin/python3 -m pip install ncnn
"""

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

        # Depth
        self.depth_topic = rospy.get_param(
            "~depth_topic",
            "/camera/depth/image_raw"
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
        self.filtered_depth_pub = rospy.Publisher(
            "/camera/depth/image_filtered", 
            Image,
            queue_size=1
            )


        # 修改：使用 message_filters 同步訂閱 RGB 與 Depth
        self.rgb_sub = message_filters.Subscriber(self.image_topic, Image)
        self.depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], 
            queue_size=3, 
            slop=0.04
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
    def image_callback(self, rgb_msg, depth_msg):

        if self.processing:
            return

        self.frame_count += 1

        if self.frame_count % self.inference_every_n_frames != 0:
            return

        self.processing = True

        try:
            # ====================================================
            # 1. RGB / Depth 轉換
            # ====================================================

            cv_image = self.bridge.imgmsg_to_cv2(
                rgb_msg,
                desired_encoding="bgr8"
            )

            # 保留原始 Depth 格式
            cv_depth = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding="passthrough"
            )

            h, w = cv_image.shape[:2]

            # ====================================================
            # 2. 檢查 RGB / Depth 尺寸
            # ====================================================

            if cv_depth.shape[:2] != (h, w):
                rospy.logerr_throttle(
                    2.0,
                    "RGB and Depth image size mismatch: RGB=%s Depth=%s",
                    str(cv_image.shape),
                    str(cv_depth.shape)
                )
                return

            # ====================================================
            # 3. YOLO 推論
            # ====================================================

            results = self.model.predict(
                cv_image,
                conf=self.conf_threshold,
                verbose=False
            )[0]

            combined_mask = np.zeros(
                (h, w),
                dtype=np.uint8
            )

            # ====================================================
            # 4. 建立動態物件 Bounding Box Mask
            # ====================================================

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

                    if class_name not in self.dynamic_classes:
                        continue

                    x1, y1, x2, y2 = box.astype(int)

                    # 限制座標範圍
                    x1 = max(0, min(x1, w))
                    y1 = max(0, min(y1, h))
                    x2 = max(0, min(x2, w))
                    y2 = max(0, min(y2, h))

                    # 填滿動態物件區域
                    combined_mask[y1:y2, x1:x2] = 255

            # ====================================================
            # 5. 動態區域 Mask
            # ====================================================

            dynamic_area = combined_mask > 0

            # ====================================================
            # 6. 過濾 RGB
            # ====================================================

            filtered_rgb = cv_image.copy()

            filtered_rgb[dynamic_area] = 0

            out_rgb_msg = self.numpy_to_ros_image(
                filtered_rgb,
                rgb_msg.header,
                "bgr8"
            )

            self.filtered_rgb_pub.publish(out_rgb_msg)

            # ====================================================
            # 7. 過濾 Depth
            # ====================================================

            filtered_depth = cv_depth.copy()

            # 動態物件區域深度設為 0
            filtered_depth[dynamic_area] = 0

            # 保留原始 Depth encoding
            out_depth_msg = self.bridge.cv2_to_imgmsg(
                filtered_depth,
                encoding="passthrough"
            )

            # 使用原始 Depth Header
            out_depth_msg.header = depth_msg.header

            self.filtered_depth_pub.publish(out_depth_msg)

            # ====================================================
            # 8. Debug
            # ====================================================

            rospy.loginfo_throttle(
                5.0,
                "YOLO RGB-D filtering running | RGB: %s | Depth: %s | Encoding: %s",
                str(cv_image.shape),
                str(filtered_depth.shape),
                depth_msg.encoding
            )

        except Exception as e:

            rospy.logerr(
                "YOLO RGB-D Error: %s",
                str(e)
            )

            rospy.logerr(traceback.format_exc())

        finally:

            self.processing = False


if __name__ == "__main__":
    try:
        node = YoloSegNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass