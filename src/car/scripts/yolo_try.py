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


import os
import time
import csv
import matplotlib
matplotlib.use("Agg")  # Raspberry Pi 無 GUI 環境使用
import matplotlib.pyplot as plt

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

        # ============================================================
        # FPS Monitoring
        # ============================================================

        self.fps_records = []

        self.start_time = time.perf_counter()
        self.last_output_time = None

        self.output_dir = rospy.get_param(
            "~fps_output_dir",
            "/ros_ws/src/car/logs"
        )

        os.makedirs(self.output_dir, exist_ok=True)

        self.fps_image_path = os.path.join(
            self.output_dir,
            "yolo_fps.png"
        )

        self.fps_csv_path = os.path.join(
            self.output_dir,
            "yolo_fps.csv"
        )

        # 程式結束時自動輸出圖表
        rospy.on_shutdown(self.save_fps_chart)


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
                "car"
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

        
    def save_fps_chart(self):
        if len(self.fps_records) == 0:
            rospy.logwarn("No FPS records available.")
            return

        try:

            # ====================================================
            # 1. 整理資料
            # ====================================================

            elapsed = [
                item["elapsed_time"]
                for item in self.fps_records
            ]

            fps_values = [
                item["fps"]
                for item in self.fps_records
            ]

            processing_values = [
                item["processing_time"]
                for item in self.fps_records
            ]

            valid_fps = fps_values[1:] if len(fps_values) > 1 else fps_values

            avg_fps = np.mean(valid_fps)
            max_fps = np.max(valid_fps)
            min_fps = np.min(valid_fps)

            avg_processing = np.mean(processing_values)

            # ====================================================
            # 2. 輸出 CSV
            # ====================================================

            with open(
                self.fps_csv_path,
                "w",
                newline=""
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    "Elapsed Time (s)",
                    "FPS",
                    "Processing Time (ms)"
                ])

                for item in self.fps_records:

                    writer.writerow([
                        item["elapsed_time"],
                        item["fps"],
                        item["processing_time"]
                    ])

            # ====================================================
            # 3. 繪製 FPS 圖表
            # ====================================================

            fig, ax = plt.subplots(figsize=(12, 6))

            ax.plot(
                elapsed,
                fps_values,
                label="YOLO Output FPS",
                linewidth=1.5
            )

            ax.axhline(
                avg_fps,
                linestyle="--",
                label="Average FPS"
            )

            ax.set_title("YOLO RGB-D Filtering FPS Performance")

            ax.set_xlabel("Elapsed Time (seconds)")
            ax.set_ylabel("FPS")

            ax.grid(True, linestyle="--", alpha=0.5)

            ax.legend()

            # 顯示統計資料
            stats = (
                "Average FPS: {:.2f}\n"
                "Maximum FPS: {:.2f}\n"
                "Minimum FPS: {:.2f}\n"
                "Average Processing: {:.2f} ms"
            ).format(
                avg_fps,
                max_fps,
                min_fps,
                avg_processing
            )

            ax.text(
                0.02,
                0.98,
                stats,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(
                    boxstyle="round",
                    alpha=0.8
                )
            )

            fig.tight_layout()

            fig.savefig(
                self.fps_image_path,
                dpi=150
            )

            plt.close(fig)

            rospy.loginfo("FPS chart saved: %s", self.fps_image_path)
            rospy.loginfo("FPS CSV saved: %s", self.fps_csv_path)

            rospy.loginfo(
                "FPS Summary | AVG: %.2f | MAX: %.2f | MIN: %.2f",
                avg_fps,
                max_fps,
                min_fps
            )

        except Exception as e:

            rospy.logerr("FPS chart error: %s", str(e))
            rospy.logerr(traceback.format_exc())
    
    @torch.no_grad()
    def image_callback(self, rgb_msg, depth_msg):

        if self.processing:
            return

        self.frame_count += 1

        if self.frame_count % self.inference_every_n_frames != 0:
            return

        self.processing = True
        # 開始計時
        frame_start_time = time.perf_counter()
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
            # FPS Recording
            # ====================================================

            current_time = time.perf_counter()

            # 單幀處理時間（毫秒）
            processing_time = (
                current_time - frame_start_time
            ) * 1000.0

            # 計算實際輸出 FPS
            if self.last_output_time is None:
                fps = 0.0
            else:
                time_interval = current_time - self.last_output_time

                fps = 1.0 / time_interval if time_interval > 0 else 0.0

            self.last_output_time = current_time

            # 累積執行時間
            elapsed_time = current_time - self.start_time

            # 儲存紀錄
            self.fps_records.append({
                "elapsed_time": elapsed_time,
                "fps": fps,
                "processing_time": processing_time
            })

            rospy.loginfo_throttle(
                2.0,
                "YOLO FPS: %.2f | Processing: %.2f ms",
                fps,
                processing_time
            )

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