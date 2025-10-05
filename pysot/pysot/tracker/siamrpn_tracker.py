# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import transforms
from D_IOUAT_util import overlap_ratio, get_diff, orthogonal_perturbation, forward_perturbation

from pysot.core.config import cfg
from pysot.utils.anchor import Anchors
from pysot.tracker.base_tracker import SiameseTracker


class SiamRPNTracker(SiameseTracker):
    def __init__(self, model):
        super(SiamRPNTracker, self).__init__()
        self.score_size = (cfg.TRACK.INSTANCE_SIZE - cfg.TRACK.EXEMPLAR_SIZE) // \
            cfg.ANCHOR.STRIDE + 1 + cfg.TRACK.BASE_SIZE
        self.anchor_num = len(cfg.ANCHOR.RATIOS) * len(cfg.ANCHOR.SCALES)
        hanning = np.hanning(self.score_size)
        window = np.outer(hanning, hanning)
        self.window = np.tile(window.flatten(), self.anchor_num)
        self.anchors = self.generate_anchor(self.score_size)
        self.model = model
        self.model.eval()

    def generate_anchor(self, score_size):
        anchors = Anchors(cfg.ANCHOR.STRIDE,
                          cfg.ANCHOR.RATIOS,
                          cfg.ANCHOR.SCALES)
        anchor = anchors.anchors
        x1, y1, x2, y2 = anchor[:, 0], anchor[:, 1], anchor[:, 2], anchor[:, 3]
        anchor = np.stack([(x1+x2)*0.5, (y1+y2)*0.5, x2-x1, y2-y1], 1)
        total_stride = anchors.stride
        anchor_num = anchor.shape[0]
        anchor = np.tile(anchor, score_size * score_size).reshape((-1, 4))
        ori = - (score_size // 2) * total_stride
        xx, yy = np.meshgrid([ori + total_stride * dx for dx in range(score_size)],
                             [ori + total_stride * dy for dy in range(score_size)])
        xx, yy = np.tile(xx.flatten(), (anchor_num, 1)).flatten(), \
            np.tile(yy.flatten(), (anchor_num, 1)).flatten()
        anchor[:, 0], anchor[:, 1] = xx.astype(np.float32), yy.astype(np.float32)
        return anchor

    def _convert_bbox(self, delta, anchor):
        delta = delta.permute(1, 2, 3, 0).contiguous().view(4, -1)
        delta = delta.data.cpu().numpy()

        delta[0, :] = delta[0, :] * anchor[:, 2] + anchor[:, 0]
        delta[1, :] = delta[1, :] * anchor[:, 3] + anchor[:, 1]
        delta[2, :] = np.exp(delta[2, :]) * anchor[:, 2]
        delta[3, :] = np.exp(delta[3, :]) * anchor[:, 3]
        return delta

    def _convert_score(self, score):
        score = score.permute(1, 2, 3, 0).contiguous().view(2, -1).permute(1, 0)
        score = F.softmax(score, dim=1).detach()[:, 1].cpu().numpy()
        return score

    def _bbox_clip(self, cx, cy, width, height, boundary):
        cx = max(0, min(cx, boundary[1]))
        cy = max(0, min(cy, boundary[0]))
        width = max(10, min(width, boundary[1]))
        height = max(10, min(height, boundary[0]))
        return cx, cy, width, height

    def init(self, img, bbox):
        """
        args:
            img(np.ndarray): BGR image
            bbox: (x, y, w, h) bbox
        """
        self.center_pos = np.array([bbox[0]+(bbox[2]-1)/2,
                                    bbox[1]+(bbox[3]-1)/2])
        self.size = np.array([bbox[2], bbox[3]])

        # calculate z crop size
        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = round(np.sqrt(w_z * h_z))

        # calculate channle average
        self.channel_average = np.mean(img, axis=(0, 1))

        # get crop
        z_crop = self.get_subwindow(img, self.center_pos,
                                    cfg.TRACK.EXEMPLAR_SIZE,
                                    s_z, self.channel_average)
        self.model.template(z_crop)
        self.last_box = bbox
        self.frame = 0
    def track(self, img):
        """
        args:
            img(np.ndarray): BGR image
        return:
            bbox(list):[x, y, width, height]
        """
        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = np.sqrt(w_z * h_z)
        scale_z = cfg.TRACK.EXEMPLAR_SIZE / s_z
        s_x = s_z * (cfg.TRACK.INSTANCE_SIZE / cfg.TRACK.EXEMPLAR_SIZE)
        x_crop = self.get_subwindow(img, self.center_pos,
                                    cfg.TRACK.INSTANCE_SIZE,
                                    round(s_x), self.channel_average)

        outputs = self.model.track(x_crop)

        score = self._convert_score(outputs['cls'])
        pred_bbox = self._convert_bbox(outputs['loc'], self.anchors)

        def change(r):
            return np.maximum(r, 1. / r)

        def sz(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        # scale penalty
        s_c = change(sz(pred_bbox[2, :], pred_bbox[3, :]) /
                     (sz(self.size[0]*scale_z, self.size[1]*scale_z)))

        # aspect ratio penalty
        r_c = change((self.size[0]/self.size[1]) /
                     (pred_bbox[2, :]/pred_bbox[3, :]))
        penalty = np.exp(-(r_c * s_c - 1) * cfg.TRACK.PENALTY_K)
        pscore = penalty * score

        # window penalty
        pscore = pscore * (1 - cfg.TRACK.WINDOW_INFLUENCE) + \
            self.window * cfg.TRACK.WINDOW_INFLUENCE
        best_idx = np.argmax(pscore)

        bbox = pred_bbox[:, best_idx] / scale_z
        lr = penalty[best_idx] * score[best_idx] * cfg.TRACK.LR

        cx = bbox[0] + self.center_pos[0]
        cy = bbox[1] + self.center_pos[1]

        # smooth bbox
        width = self.size[0] * (1 - lr) + bbox[2] * lr
        height = self.size[1] * (1 - lr) + bbox[3] * lr

        # clip boundary
        cx, cy, width, height = self._bbox_clip(cx, cy, width,
                                                height, img.shape[:2])

        # udpate state
        self.center_pos = np.array([cx, cy])
        self.size = np.array([width, height])

        bbox = [cx - width / 2,
                cy - height / 2,
                width,
                height]
        best_score = score[best_idx]
        return {
                'bbox': bbox,
                'best_score': best_score
               }
    def track_w(self, img):
        """
        args:
            img(np.ndarray): BGR image
        return:
            bbox(list):[x, y, width, height]
        """
        self.frame+=1
        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = np.sqrt(w_z * h_z)
        scale_z = cfg.TRACK.EXEMPLAR_SIZE / s_z
        s_x = s_z * (cfg.TRACK.INSTANCE_SIZE / cfg.TRACK.EXEMPLAR_SIZE)
        x_crop = self.get_subwindow(img, self.center_pos,
                                    cfg.TRACK.INSTANCE_SIZE,
                                    round(s_x), self.channel_average)

        orig_cls,loc,orig_xf = self.model.track(x_crop)
        # orig_score = self._convert_score(outputs['cls'])
        orig_xf = torch.cat((orig_xf[0], orig_xf[1], orig_xf[2]),dim=0)
        #     # orig_score = torch.from_numpy(orig_score)
        # pred_bbox = self._convert_bbox(outputs['loc'], self.anchors)
        if self.frame==1:
            last_per1 = 0
            iteration = 10
        elif self.frame % 30 == 0:
            last_per1 = 0
            iteration = 10
        else:
            # last_per1 = self.last_per1
            last_per1 = 0
            iteration = 10
        epsilon = 10
        alpha = epsilon / iteration
        x_crop = x_crop
        x_crop_init = x_crop + last_per1
        x_crop_init = torch.clamp(x_crop_init, 0, 255)
        criterion = torch.nn.KLDivLoss(reduction='batchmean')
        x_adv = x_crop_init.clone().detach()
        x_adv.requires_grad = True
        for i in range(iteration):
            if i == 0:
                delta = torch.zeros_like(x_crop)
                delta.data.uniform_(0.0, 1.0)
                delta.data = delta.data * epsilon
                adv_cls,loc,adv_xf = self.model.track(x_crop+delta)
            else:
                adv_cls,loc,adv_xf = self.model.track(x_crop)
            adv_xf = torch.cat((adv_xf[0],adv_xf[1],adv_xf[2]),dim=0)
            # pred_bbox = self._convert_bbox(outputs['loc'], self.anchors)
            loss_heatmap = criterion(adv_xf.log_softmax(dim=-1), orig_xf.softmax(dim=-1))
            loss = loss_heatmap
            self.model.zero_grad()
            if x_adv.grad is not None:
                x_adv.grad.data.fill_(0)
            loss.backward()
            x_adv.retain_grad()
            grad = x_adv.grad
            sign_grad = grad.sign()
            x_adv = x_adv + sign_grad * alpha
            x_adv = x_crop + torch.clip(x_adv - x_crop, -10, 10)
            x_adv = torch.clip(x_adv, 0, 255)
            x_adv = x_adv.clone().detach()
            x_adv.requires_grad = True
        self.last_per1 = x_adv - x_crop
        cls,loc,xf = self.model.track(x_adv)
        score = self._convert_score(cls)
        pred_bbox = self._convert_bbox(loc, self.anchors)
        def change(r):
            return np.maximum(r, 1. / r)

        def sz(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        # scale penalty
        s_c = change(sz(pred_bbox[2, :], pred_bbox[3, :]) /
                     (sz(self.size[0]*scale_z, self.size[1]*scale_z)))

        # aspect ratio penalty
        r_c = change((self.size[0]/self.size[1]) /
                     (pred_bbox[2, :]/pred_bbox[3, :]))
        penalty = np.exp(-(r_c * s_c - 1) * cfg.TRACK.PENALTY_K)
        pscore = penalty * score

        # window penalty
        pscore = pscore * (1 - cfg.TRACK.WINDOW_INFLUENCE) + \
            self.window * cfg.TRACK.WINDOW_INFLUENCE
        best_idx = np.argmax(pscore)

        bbox = pred_bbox[:, best_idx] / scale_z
        lr = penalty[best_idx] * score[best_idx] * cfg.TRACK.LR

        cx = bbox[0] + self.center_pos[0]
        cy = bbox[1] + self.center_pos[1]

        # smooth bbox
        width = self.size[0] * (1 - lr) + bbox[2] * lr
        height = self.size[1] * (1 - lr) + bbox[3] * lr

        # clip boundary
        cx, cy, width, height = self._bbox_clip(cx, cy, width,
                                                height, img.shape[:2])

        # udpate state
        self.center_pos = np.array([cx, cy])
        self.size = np.array([width, height])

        bbox = [cx - width / 2,
                cy - height / 2,
                width,
                height]
        best_score = score[best_idx]
        return {
                'bbox': bbox,
                'best_score': best_score
               }

    def out_u(self, img, x_crop, scale_z):
        outputs = self.model.track(x_crop)

        score = self._convert_score(outputs['cls'])
        pred_bbox = self._convert_bbox(outputs['loc'], self.anchors)

        def change(r):
            return np.maximum(r, 1. / r)

        def sz(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        # scale penalty
        s_c = change(sz(pred_bbox[2, :], pred_bbox[3, :]) /
                     (sz(self.size[0] * scale_z, self.size[1] * scale_z)))

        # aspect ratio penalty
        r_c = change((self.size[0] / self.size[1]) /
                     (pred_bbox[2, :] / pred_bbox[3, :]))
        penalty = np.exp(-(r_c * s_c - 1) * cfg.TRACK.PENALTY_K)
        pscore = penalty * score

        # window penalty
        pscore = pscore * (1 - cfg.TRACK.WINDOW_INFLUENCE) + \
                 self.window * cfg.TRACK.WINDOW_INFLUENCE
        best_idx = np.argmax(pscore)

        bbox = pred_bbox[:, best_idx] / scale_z
        lr = penalty[best_idx] * score[best_idx] * cfg.TRACK.LR

        cx = bbox[0] + self.center_pos[0]
        cy = bbox[1] + self.center_pos[1]

        # smooth bbox
        width = self.size[0] * (1 - lr) + bbox[2] * lr
        height = self.size[1] * (1 - lr) + bbox[3] * lr

        # clip boundary
        cx, cy, width, height = self._bbox_clip(cx, cy, width,
                                                height, img.shape[:2])

        # udpate state
        self.center_pos = np.array([cx, cy])
        self.size = np.array([width, height])

        bbox = [cx - width / 2,
                cy - height / 2,
                width,
                height]
        best_score = score[best_idx]
        return {
            'bbox': bbox,
            'best_score': best_score
        }
    def out(self, img, x_crop, scale_z):
        outputs = self.model.track(x_crop)

        score = self._convert_score(outputs['cls'])
        pred_bbox = self._convert_bbox(outputs['loc'], self.anchors)

        def change(r):
            return np.maximum(r, 1. / r)

        def sz(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        # scale penalty
        s_c = change(sz(pred_bbox[2, :], pred_bbox[3, :]) /
                     (sz(self.size[0] * scale_z, self.size[1] * scale_z)))

        # aspect ratio penalty
        r_c = change((self.size[0] / self.size[1]) /
                     (pred_bbox[2, :] / pred_bbox[3, :]))
        penalty = np.exp(-(r_c * s_c - 1) * cfg.TRACK.PENALTY_K)
        pscore = penalty * score

        # window penalty
        pscore = pscore * (1 - cfg.TRACK.WINDOW_INFLUENCE) + \
                 self.window * cfg.TRACK.WINDOW_INFLUENCE
        best_idx = np.argmax(pscore)

        bbox = pred_bbox[:, best_idx] / scale_z
        lr = penalty[best_idx] * score[best_idx] * cfg.TRACK.LR

        cx = bbox[0] + self.center_pos[0]
        cy = bbox[1] + self.center_pos[1]

        # smooth bbox
        width = self.size[0] * (1 - lr) + bbox[2] * lr
        height = self.size[1] * (1 - lr) + bbox[3] * lr

        # clip boundary
        cx, cy, width, height = self._bbox_clip(cx, cy, width,
                                                height, img.shape[:2])

        # udpate state
        # self.center_pos = np.array([cx, cy])
        # self.size = np.array([width, height])

        bbox = [cx - width / 2,
                cy - height / 2,
                width,
                height]
        best_score = score[best_idx]
        return {
            'bbox': bbox,
            'best_score': best_score
        }

    def track_adv(self, img, diff):
        """
        args:
            img(np.ndarray): BGR image
        return:
            bbox(list):[x, y, width, height]
        """
        self.frame += 1
        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = np.sqrt(w_z * h_z)
        scale_z = cfg.TRACK.EXEMPLAR_SIZE / s_z
        s_x = s_z * (cfg.TRACK.INSTANCE_SIZE / cfg.TRACK.EXEMPLAR_SIZE)
        x_crop = self.get_subwindow(img, self.center_pos,
                                    cfg.TRACK.INSTANCE_SIZE,
                                    round(s_x), self.channel_average)
        # get the final box result
        if self.frame == 1:
            last_preturb1 = torch.zeros((3, 255, 255)).cuda()
            last_preturb2 = torch.zeros((3, 255, 255)).cuda()
        else:
            last_preturb1 = self.last_preturb1
            last_preturb2 = self.last_preturb2
        # if self.frame_id == 1:
        #     r_last_box = self.last_box
        # else:
        #     r_last_box = self.r_last_box
        last_box = self.last_box
        out_orig = self.out(img, x_crop, scale_z)['bbox']
        # ------- LOCALIZATION ------- #
        # out_orig = que.get()
        # score_map = np.max(self.score.reshape(5, 25, 25), axis=0)
        # black-box IoU attack
        para_rate = 0.9
        perturb_max = 300
        l2_norm = 0
        # heavy noise image
        if self.frame == 1:
            image_resize = transforms.Resize((256, 256))(x_crop)
            opt_noise = diff.image_editing_sample(image_resize)
            self.image_noise = transforms.Resize((x_crop.shape[2], x_crop.shape[3]))(opt_noise[0]).type(torch.float32)
            self.image_noise = self.image_noise
        image_noise = self.image_noise
        image_noise = torch.clip(image_noise, 0, 255)
        out_opt_noise = self.out(img, image_noise, scale_z)['bbox']
        score1 = overlap_ratio(torch.tensor(out_orig), torch.tensor(out_opt_noise))
        score2 = overlap_ratio(torch.tensor(last_box), torch.tensor(out_opt_noise))
        target_score = para_rate * score1 + (1 - para_rate) * score2
        # image_resize = transforms.Resize((256, 256))(x_crop)
        # opt_noise = diff.image_editing_sample(image_resize)
        # opt_noise_outputs = []
        # for i in range(len(opt_noise)):
        #     opt_noise[i] = transforms.Resize((x_crop.shape[2], x_crop.shape[3]))(opt_noise[i]).type(torch.float32)
        #     out_opt_noise = self.out(opt_noise[i], x_amask_arr, resize_factor, H, W)
        #     score1 = overlap_ratio(torch.tensor(out_orig), torch.tensor(out_opt_noise))
        #     score2 = overlap_ratio(torch.tensor(last_box), torch.tensor(out_opt_noise))
        #     score = para_rate * score1 + (1 - para_rate) * score2
        #     opt_noise_outputs.append(score)
        # minid = torch.argmin(torch.tensor(opt_noise_outputs))
        # image_noise = opt_noise[minid]
        # target_score = opt_noise_outputs[minid]
        # heavy_noise = (torch.randint(-1, 2, (1, 3, 255, 255)) * 128).cuda()
        # image_noise = x_crop + heavy_noise
        # image_noise = torch.clip(image_noise, 0, 255)
        # out_opt_noise = self.out(img, image_noise, scale_z)['bbox']
        # score1 = overlap_ratio(torch.tensor(out_orig), torch.tensor(out_opt_noise))
        # score2 = overlap_ratio(torch.tensor(last_box), torch.tensor(out_opt_noise))
        # target_score = para_rate * score1 + (1 - para_rate) * score2

        noise_sample = image_noise - 127.5
        clean_sample_init = x_crop - 127.5
        adversarial_sample = x_crop - 127.5
        if target_score < 0.8:
            # parameters
            epsilon = 0.005
            delta = 0.015
            weight = 0.25
            gama = 0.0075
            w = 0.9
            c_1 = 1.6
            c_2 = 2
            p_num = 5
            i_num = 10
            v_sample = []
            x_sample = []
            p_up = np.zeros(p_num)
            xb_sample = []
            ioub_sample = []
            gb_score = 1
            gb_sample = 0
            # Move a small step
            while True:
                # Initialize with previous perturbations
                clean_sample = clean_sample_init + weight * last_preturb1 + weight * last_preturb2
                trial_sample = clean_sample + forward_perturbation(
                    epsilon * get_diff(clean_sample[0], noise_sample[0]), adversarial_sample, noise_sample)
                adversarial_sample = torch.clip(trial_sample, -127.5, 127.5)
                break

            # print("\t#{}".format(d_step))
            for i in np.arange(p_num):
                trial_sample = adversarial_sample + orthogonal_perturbation(delta,
                                                                            adversarial_sample[0],
                                                                            noise_sample[0])
                trial_sample = torch.clip(trial_sample, -127.5, 127.5)
                # query
                outputs_adv = self.out(img,trial_sample + 127.5, scale_z)['bbox']
                # IoU score
                score_1 = overlap_ratio(torch.tensor(out_orig),
                                        torch.tensor(outputs_adv))
                score_2 = overlap_ratio(torch.tensor(last_box), torch.tensor(outputs_adv))
                score = para_rate * score_1 + (1 - para_rate) * score_2
                xb_sample.append(trial_sample)
                ioub_sample.append(score)
                x_sample.append(trial_sample)
                v_sample.append(trial_sample - adversarial_sample)
                if score < gb_score:
                    gb_score = score
                    gb_sample = trial_sample
            v_sample = torch.stack(v_sample)
            x_sample = torch.stack(x_sample)
            xb_sample = torch.stack(xb_sample)
            for i in np.arange(i_num - 1):
                r_1 = np.random.random()
                r_2 = np.random.random()
                v_sample = w * v_sample + c_1 * r_1 * (xb_sample - x_sample) + c_2 * r_2 * (gb_sample - x_sample)
                for j in np.arange(p_num):
                    if p_up[j] > 1:
                        continue
                    x_sample[j] = x_sample[j] + v_sample[j]
                    l2_norm = torch.mean(get_diff(clean_sample_init[0], x_sample[j][0]))
                    if l2_norm > perturb_max:
                        p_up[j] += 1
                    else:
                        p_up[j] = 0
                    if p_up[j] > 1:
                        continue
                    outputs_adv = self.out(img, x_sample[j] + 127.5, scale_z)['bbox']
                    # IoU score
                    score_1 = overlap_ratio(torch.tensor(out_orig),
                                            torch.tensor(outputs_adv))
                    score_2 = overlap_ratio(torch.tensor(last_box), torch.tensor(outputs_adv))
                    score = para_rate * score_1 + (1 - para_rate) * score_2
                    if score < ioub_sample[j]:
                        ioub_sample[j] = score
                        xb_sample[j] = x_sample[j]
                    if score < gb_score:
                        gb_score = score
                        gb_sample = x_sample[j]
                if p_up.all():
                    break
                trial_sample = gb_sample + orthogonal_perturbation(gama,
                                                                   gb_sample[0],
                                                                   noise_sample[0])
                trial_sample = torch.clip(trial_sample, -127.5, 127.5)
                # query
                outputs_adv = self.out(img,trial_sample + 127.5, scale_z)['bbox']
                # IoU score
                score_1 = overlap_ratio(torch.tensor(out_orig),
                                        torch.tensor(outputs_adv))
                score_2 = overlap_ratio(torch.tensor(last_box), torch.tensor(outputs_adv))
                score = para_rate * score_1 + (1 - para_rate) * score_2
                ioub_sample_tensor = torch.tensor(ioub_sample, dtype=torch.float32)
                max_arg = torch.argmax(ioub_sample_tensor)
                min_arg = torch.argmin(ioub_sample_tensor)
                if score < ioub_sample[max_arg]:
                    ioub_sample[max_arg] = score
                    x_sample[max_arg] = trial_sample
                    xb_sample[max_arg] = trial_sample
                    v_sample[max_arg] = trial_sample - gb_sample + v_sample[min_arg]
                if score < gb_score:
                    gb_score = score
                    gb_sample = trial_sample

            self.last_preturb1 = gb_sample - clean_sample_init
            self.last_preturb2 = gb_sample - clean_sample
            x_crop_adv = gb_sample + 127.5
        else:
            adversarial_sample = x_crop + last_preturb1
            adversarial_sample = torch.clip(adversarial_sample, 0, 255)
            self.last_preturb1 = last_preturb1
            self.last_preturb2 = last_preturb2
            x_crop_adv = adversarial_sample
        # if target_score < 0.8:
        #     # parameters
        #     epsilon = 0.003
        #     delta = 0.003
        #     weight = 0.25
        #     # Move a small step
        #     while True:
        #         # Initialize with previous perturbations
        #         clean_sample = clean_sample_init + weight * last_preturb1 + weight * last_preturb2
        #         trial_sample = clean_sample + forward_perturbation(
        #             epsilon * get_diff(clean_sample[0], noise_sample[0]), adversarial_sample, noise_sample)
        #         trial_sample = torch.clip(trial_sample, -127.5, 127.5)
        #         outputs_adv = self.out(img,trial_sample + 127.5, scale_z)['bbox']
        #         # IoU score
        #         threshold_1 = overlap_ratio(torch.tensor(out_orig), torch.tensor(outputs_adv))
        #         threshold_2 = overlap_ratio(torch.tensor(last_box), torch.tensor(outputs_adv))
        #         threshold = para_rate * threshold_1 + (1 - para_rate) * threshold_2
        #         adversarial_sample = trial_sample
        #         break
        #
        #     while True:
        #         # Tangential direction
        #         d_step = 0
        #         while True:
        #             d_step += 1
        #             # print("\t#{}".format(d_step))
        #             trial_samples = []
        #             score_sum = []
        #             for i in np.arange(10):
        #                 trial_sample = adversarial_sample + orthogonal_perturbation(delta,
        #                                                                             adversarial_sample[0],
        #                                                                             noise_sample[0])
        #                 trial_sample = torch.clip(trial_sample, -127.5, 127.5)
        #                 # query
        #                 outputs_adv = self.out(img,trial_sample + 127.5, scale_z)['bbox']
        #                 # IoU score
        #                 score_1 = overlap_ratio(torch.tensor(out_orig),
        #                                         torch.tensor(outputs_adv))
        #                 score_2 = overlap_ratio(torch.tensor(last_box), torch.tensor(outputs_adv))
        #                 score = para_rate * score_1 + (1 - para_rate) * score_2
        #                 score_sum = np.hstack((score_sum, score))
        #                 trial_samples.append(trial_sample)
        #             d_score = np.mean(score_sum <= float(threshold))
        #             if d_score > 0.0:
        #                 if d_score < 0.3:
        #                     delta /= 0.9
        #                 elif d_score > 0.7:
        #                     delta *= 0.9
        #                 adversarial_sample = trial_samples[np.argmin(score_sum)]
        #                 threshold = score_sum[np.argmin(score_sum)]
        #                 break
        #             elif d_step >= 5 or delta > 0.3:
        #                 break
        #             else:
        #                 delta /= 0.9
        #         # Normal direction
        #         e_step = 0
        #         while True:
        #             e_step += 1
        #             trial_sample = adversarial_sample + forward_perturbation(
        #                 epsilon * get_diff(adversarial_sample[0], noise_sample[0]), adversarial_sample,
        #                 noise_sample)
        #             trial_sample = torch.clip(trial_sample, -127.5, 127.5)
        #             # query
        #             outputs_adv = self.out(img,trial_sample + 127.5, scale_z)['bbox']
        #             l2_norm = torch.mean(get_diff(clean_sample_init[0], trial_sample[0]))
        #             # IoU score
        #             threshold_1 = overlap_ratio(torch.tensor(out_orig),
        #                                         torch.tensor(outputs_adv))
        #             threshold_2 = overlap_ratio(torch.tensor(last_box), torch.tensor(outputs_adv))
        #             threshold_sum = para_rate * threshold_1 + (1 - para_rate) * threshold_2
        #
        #             if threshold_sum <= threshold:
        #                 adversarial_sample = trial_sample
        #                 epsilon *= 0.9
        #                 threshold = threshold_sum
        #                 break
        #             elif e_step >= 30 or l2_norm > perturb_max:
        #                 break
        #             else:
        #                 epsilon /= 0.9
        #
        #         if threshold <= target_score or l2_norm > perturb_max:
        #             adversarial_sample = torch.clip(adversarial_sample, -127.5, 127.5)
        #             # l2_norm = torch.mean(get_diff(clean_sample_init[0], adversarial_sample[0]))
        #             break
        #
        #     self.last_preturb1 = adversarial_sample - clean_sample_init
        #     self.last_preturb2 = adversarial_sample - clean_sample
        #     x_crop = adversarial_sample + 127.5
        # else:
        #     adversarial_sample = x_crop + last_preturb1
        #     adversarial_sample = torch.clip(adversarial_sample, 0, 255)
        #     x_crop = adversarial_sample
        #     self.last_preturb1 = last_preturb1
        #     self.last_preturb2 = last_preturb2
        # l2_norm = torch.mean(get_diff(clean_sample_init[0], x_crop[0] - 127.5))
        self.last_box = out_orig
        out_result = self.out_u(img, x_crop_adv,scale_z)
        return out_result, x_crop, x_crop_adv
