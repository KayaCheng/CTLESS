# DaT-CTLESS Reproduction Notes

## a. project goal
This repo aims to reproduce the DaT-CTLESS pipeline for the transmission-less attenuation compensation in dat spect.
The core idea is to estimate an attenuation map from photopeak-window and scatter-window SPECT data without using CT.

## b. Overall Pipeline

g_pp, g_sc
→ non-AC reconstruction f_pp, f_sc
→ 3D U-Net / Attention U-Net segmentation
→ attenuation-region masks
→ assign predefined attenuation coefficients
→ estimated attenuation map μ_hat
→ final AC reconstruction
→ CTLESS-corrected DaT-SPECT image
