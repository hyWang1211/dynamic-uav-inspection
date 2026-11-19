"""TensorBoard 训练指标写入逻辑的轻量测试。

这里使用内存中的模拟 writer，不创建真实事件文件。这样即使测试环境没有安装
TensorBoard，也能验证标签映射、数值转换和 global_step 是否正确。
"""

from train import TENSORBOARD_SCALARS, write_tensorboard_scalars


class RecordingWriter:
    """只实现被训练脚本使用的 add_scalar 接口，并记录所有调用。"""

    def __init__(self) -> None:
        self.calls = []

    def add_scalar(self, tag: str, value: float, global_step: int) -> None:
        self.calls.append((tag, value, global_step))


def test_all_configured_tensorboard_scalars_are_written() -> None:
    # 同一个 record 字段可能被多个标签引用，因此按字段名构造唯一测试值。
    record_keys = sorted(set(TENSORBOARD_SCALARS.values()))
    record = {key: index + 0.25 for index, key in enumerate(record_keys)}
    writer = RecordingWriter()

    write_tensorboard_scalars(writer, record, update=17)

    assert len(writer.calls) == len(TENSORBOARD_SCALARS)
    actual = {tag: (value, step) for tag, value, step in writer.calls}
    for tag, record_key in TENSORBOARD_SCALARS.items():
        assert actual[tag] == (float(record[record_key]), 17)
