"""ROS 2 node wrapping IntentionInferenceService using trained PyTorch checkpoints."""

from __future__ import annotations

import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from aura_interfaces.msg import IntentionPrediction as IntentionPredictionMsg

from src.common.config import PROJECT_ROOT
from src.common.schemas import HumanState, ObjectState, Pose3D, SceneState
from src.perception.features import TemporalWindowBuffer
from src.prediction.inference import IntentionInferenceService


class AuraPredictionNode(Node):
    def __init__(self) -> None:
        super().__init__("aura_prediction_node", namespace="/sim/aura")
        ckpt = PROJECT_ROOT / "models" / "checkpoints" / "st_transformer_best.pt"
        self.service = IntentionInferenceService(checkpoint_path=ckpt if ckpt.exists() else None)
        self.window_buf = TemporalWindowBuffer(window_size=30)
        self.pub_pred = self.create_publisher(IntentionPredictionMsg, "/sim/aura/intention_prediction", 10)
        self.sub_obs = self.create_subscription(String, "/sim/aura/perception_scene_bundle", self._on_bundle, 10)

    def _on_bundle(self, msg: String) -> None:
        payload = json.loads(msg.data)
        human = HumanState.model_validate(payload["human"])
        scene = SceneState.model_validate(payload["scene"])
        win = self.window_buf.push(human, scene)
        pred = self.service.predict(win, timestamp=scene.timestamp)

        out = IntentionPredictionMsg()
        out.header.stamp = self.get_clock().now().to_msg()
        out.model_name = pred.model_name
        out.predicted_action = pred.predicted_action.value
        out.target_object = pred.target_object.value
        out.action_labels = list(pred.action_probabilities.keys())
        out.action_probabilities = [float(v) for v in pred.action_probabilities.values()]
        out.target_labels = list(pred.target_probabilities.keys())
        out.target_probabilities = [float(v) for v in pred.target_probabilities.values()]
        out.prediction_horizon_seconds = float(pred.prediction_horizon_seconds)
        out.confidence = float(pred.confidence)
        out.uncertainty = float(pred.uncertainty)
        out.epistemic_uncertainty = float(pred.epistemic_uncertainty)
        out.aleatoric_uncertainty = float(pred.aleatoric_uncertainty)
        out.ood_score = float(pred.ood_score)
        out.is_ambiguous = bool(pred.is_ambiguous)
        self.pub_pred.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AuraPredictionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
