from ultralytics import YOLO
import sys
import threading
from datetime import datetime
from io import StringIO
from contextlib import contextmanager

@contextmanager
def capture_terminal_output(save_interval=10, log_file="terminal_output.log"):
    """
    上下文管理器，自动捕获和定时保存终端输出

    Args:
        save_interval: 保存间隔（秒）
        log_file: 日志文件路径
    """

    class OutputCapture:

        def __init__(self, save_interval, log_file):
            self.save_interval = save_interval
            self.log_file = log_file
            self.original_stdout = sys.stdout
            self.buffer = StringIO()
            self.running = True
            self.timer = None

        def write(self, text):
            self.original_stdout.write(text)
            self.buffer.write(text)

        def flush(self):
            self.original_stdout.flush()

        def start_timer(self):
            if self.running:
                self.timer = threading.Timer(self.save_interval,
                                             self._save_and_reschedule)
                self.timer.start()

        def _save_and_reschedule(self):
            if self.running:
                self._save_buffer()
                self.start_timer()

        def _save_buffer(self):
            content = self.buffer.getvalue()
            if content:
                try:
                    with open(self.log_file, 'a', encoding='utf-8') as f:
                        f.write(content)
                    self.buffer = StringIO()
                except Exception as e:
                    self.original_stdout.write(f"保存失败: {e}\n")

        def stop(self):
            self.running = False
            if self.timer:
                self.timer.cancel()
            self._save_buffer()

    # 创建捕获器
    capture = OutputCapture(save_interval, log_file)
    sys.stdout = capture

    try:
        # 写入开始标记
        start_time = datetime.now()
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(
                f"\n=== 开始记录 {start_time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

        print(f"开始捕获终端输出，每 {save_interval} 秒保存到 {log_file}")

        # 启动定时器
        capture.start_timer()

        yield  # 执行用户代码

    except Exception as e:
        # 捕获异常并记录
        print(f"捕获到异常: {e}")
        raise
    finally:
        # 恢复原始输出并保存剩余内容
        capture.stop()
        sys.stdout = capture.original_stdout

        # 写入结束标记
        end_time = datetime.now()
        duration = end_time - start_time
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(
                f"\n=== 结束记录 {end_time.strftime('%Y-%m-%d %H:%M:%S')} (持续: {duration}) ===\n"
            )

        print(f"终端输出已保存到 {log_file}")

# 使用示例
def long_running_task():
    """长时间运行的任务"""
    with capture_terminal_output(save_interval=60, log_file="task_output.log"):
        # 加载模型
        model = YOLO("runs/YOLOv8n-baseline/weights/best.pt")

        # 训练模型
        train_results = model.train(
            data="args.yaml",  # 数据配置文件的路径
            epochs=100,  # 训练的轮数
            imgsz=640,  # 训练图像大小
            device="0",  # 运行的设备，例如 device=0 或 device=0,1,2,3 或 device=cpu
        )

        # 在验证集上评估模型性能
        metrics = model.val()

        # # 对图像进行目标检测
        # results = model("path/to/image.jpg")
        # results[0].show()

        # 将模型导出为 ONNX 格式
        path = model.export(format="onnx")  # 返回导出的模型路径
        print("计算完成!")
if __name__ == '__main__':

    long_running_task()