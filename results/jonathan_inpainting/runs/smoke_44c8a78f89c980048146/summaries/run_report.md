# Independent inpainting run: smoke_44c8a78f89c980048146

Mode: smoke. Completed reconstructions: 6.

D1/D2 use authors released DPS with adapted external observations. A1/A2 are optional independent approximations in a separate result root. Dataset overlap with checkpoint training remains unverified.
Selection uses held-out measurements only. No experimental values were pre-filled.

## Observed aggregates

experiment_id,method,prior_model,target_dataset,domain_match,mode,n,psnr_mean,psnr_std,psnr_max,ssim_mean,ssim_std,ssim_max,lpips_mean,lpips_std,lpips_max,runtime_seconds_mean,runtime_seconds_std,runtime_seconds_max,peak_gpu_memory_mb_mean,peak_gpu_memory_mb_std,peak_gpu_memory_mb_max,expected_images,completion
D1,authors_dps,celebahq,celebahq,matched,smoke,1,9.01826295552619,,9.01826295552619,0.01568998582661152,,0.01568998582661152,1.5254671573638916,,1.5254671573638916,1.7477939350000042,,1.7477939350000042,1420.2841796875,,1420.2841796875,1,complete
D2,authors_dps,bedroom,bedroom,matched,smoke,1,7.965938566578446,,7.965938566578446,0.01391679048538208,,0.01391679048538208,1.5751878023147583,,1.5751878023147583,1.6218430210000179,,1.6218430210000179,1420.2841796875,,1420.2841796875,1,complete
E1,weak_prior,celebahq,celebahq,matched,smoke,1,15.71133125128689,,15.71133125128689,0.58299720287323,,0.58299720287323,0.4193406403064728,,0.4193406403064728,1.7332061810000141,,1.7332061810000141,2582.70654296875,,2582.70654296875,1,complete
E2,weak_prior,bedroom,celebahq,mismatched,smoke,1,14.58297392598077,,14.58297392598077,0.561221182346344,,0.561221182346344,0.5637162923812866,,0.5637162923812866,1.6321852549999676,,1.6321852549999676,2582.70654296875,,2582.70654296875,1,complete
E3,weak_prior,celebahq,bedroom,mismatched,smoke,1,14.50597753801788,,14.50597753801788,0.46320173144340515,,0.46320173144340515,0.6870430707931519,,0.6870430707931519,1.6596728299999768,,1.6596728299999768,2582.45654296875,,2582.45654296875,1,complete
E4,weak_prior,bedroom,bedroom,matched,smoke,1,14.534170827763866,,14.534170827763866,0.4840523898601532,,0.4840523898601532,0.611517608165741,,0.611517608165741,1.656181024000034,,1.656181024000034,2582.45654296875,,2582.45654296875,1,complete


## Interpretation limits

Inspect completion counts before comparing methods. Smoke budgets and pilot samples are not the full protocol.
Different images, crop/noise/mask conventions, scheduler, TopK, Adam details, DPS guidance, precision, software, and 500/1000 iteration ambiguity can explain deviations from Table 3.
LPIPS lower is better; positive reproduced-minus-paper LPIPS differences indicate worse perceptual scores.
These outputs alone cannot establish that the independent implementation matches the original code.