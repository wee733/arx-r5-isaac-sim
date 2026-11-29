"""Train MolmoAct2 on relative EEF windows using its official LeRobot trainer."""
import json
import os
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
from lerobot.scripts.lerobot_train import main
from b2arx_relative_actions import transform_chunk


if __name__ == '__main__':
    get_item = LeRobotDataset.__getitem__
    init_policy = MolmoAct2Policy.__init__
    def relative_item(self, index):
        item = get_item(self, index)
        state, action = item['observation.state'], item['action']
        item['action'] = torch.from_numpy(transform_chunk(state.numpy().reshape(13), action.numpy()))
        return item

    def audited_init(self, *args, **kwargs):
        init_policy(self, *args, **kwargs)
        frozen = [name for name, tensor in self.named_parameters() if not tensor.requires_grad]
        count = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        Path(os.environ['B2ARX_MOLMO_AUDIT']).write_text(json.dumps(
            dict(total=count, trainable=trainable, frozen=frozen, vlm_mode=self.config.train_mode_vlm), indent=2))
        if count != trainable or self.config.train_mode_vlm != 'fft':
            raise ValueError('Expected full fine-tuning')

    LeRobotDataset.__getitem__ = relative_item
    MolmoAct2Policy.__init__ = audited_init
    main()
