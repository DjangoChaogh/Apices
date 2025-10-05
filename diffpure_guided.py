# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for DiffPure. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import os

import torch
import torchvision.utils as tvu

from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults


class GuidedDiffusion(torch.nn.Module):
    def __init__(self, config, device=None):
        super().__init__()
        self.config = config
        if device is None:
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.device = device

        # load model
        model_config = model_and_diffusion_defaults()
        model_config.update(self.config['model'])
        print(f'model_config: {model_config}')
        model, diffusion = create_model_and_diffusion(**model_config)
        model.load_state_dict(torch.load(f'/data_B/renjie/IOUAT/256x256_diffusion_uncond.pt', map_location='cpu'))
        model.requires_grad_(False).eval().to(self.device)

        if model_config['use_fp16']:
            model.convert_to_fp16()

        self.model = model
        self.diffusion = diffusion
        self.betas = torch.from_numpy(diffusion.betas).float().to(self.device)

    def image_editing_sample(self, img):
        with torch.no_grad():
            assert isinstance(img, torch.Tensor)
            assert img.ndim == 4, img.ndim
            img = img.to(self.device)
            x0 = (img - 127.5) / 127.5
            xs = []
            # out_dir = os.path.join('/data_B/renjie/IOUAT/see', str(v_idx), str(idx))
            # os.makedirs(out_dir, exist_ok=True)
            # tvu.save_image((x0 + 1) * 0.5, os.path.join(out_dir, f'original_input.png'))

            e = torch.randn_like(x0)
            total_noise_levels = 150
            a = (1 - self.betas).cumprod(dim=0)
            x = x0 * a[total_noise_levels - 1].sqrt() + e * (1.0 - a[total_noise_levels - 1]).sqrt()
            # tvu.save_image((x + 1) * 0.5, os.path.join(out_dir, f'init.png'))
            # xs.append((torch.clip(x, -1, 1) + 1) * 127.5)

            for i in reversed(range(50, 150)):
                t = torch.tensor([i], device=self.device)

                x = self.diffusion.p_sample(self.model, x, t,
                                            clip_denoised=True,
                                            denoised_fn=None,
                                            cond_fn=None,
                                            model_kwargs=None)["sample"]

                # added intermediate step vis
                # if i % 50 == 0 and i is not total_noise_levels:
                    # tvu.save_image((x + 1) * 0.5, os.path.join(out_dir, f'noise_t_{i}.png'))
            xs.append((torch.clip(x, -1, 1) + 1) * 127.5)

            return xs
