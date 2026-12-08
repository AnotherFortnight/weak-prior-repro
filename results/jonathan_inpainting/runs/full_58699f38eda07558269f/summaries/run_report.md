# Independent inpainting run: full_58699f38eda07558269f

Mode: full. Completed reconstructions: 337.

D1/D2 use authors released DPS with adapted external observations. A1/A2 are optional independent approximations in a separate result root. Dataset overlap with checkpoint training remains unverified.
Selection uses held-out measurements only. No experimental values were pre-filled.

## Observed aggregates

experiment_id,method,prior_model,target_dataset,domain_match,mode,n,psnr_mean,psnr_std,psnr_max,ssim_mean,ssim_std,ssim_max,lpips_mean,lpips_std,lpips_max,runtime_seconds_mean,runtime_seconds_std,runtime_seconds_max,peak_gpu_memory_mb_mean,peak_gpu_memory_mb_std,peak_gpu_memory_mb_max,expected_images,completion
D1,authors_dps,celebahq,celebahq,matched,full,37,28.697363724861127,2.2415935629263237,33.8793845715975,0.8072874111098212,0.05560813216142577,0.9014780521392822,0.09240654855966568,0.033722529968455754,0.21281151473522186,96.95303804832434,0.23151196387939674,97.42606156800002,1436.4151182432433,0.04109974682633709,1436.421875,100,partial
D2,authors_dps,bedroom,bedroom,matched,full,100,27.763032966135228,3.9263305414253487,36.65459918051968,0.8156733036041259,0.0970425436355724,0.9499202370643616,0.1442498702928424,0.06986046646021435,0.4238046407699585,96.96556032282919,0.17513260466089806,97.46414714898856,1434.421875,0.0,1434.421875,100,complete
E2,weak_prior,bedroom,celebahq,mismatched,full,100,28.179262382828632,2.5955559397202617,33.91091385326752,0.7895766401290893,0.08491322394373418,0.9225318431854248,0.1889288131147623,0.08904474055305556,0.4907793402671814,289.88090625983006,0.39249333538486614,290.5643999219992,2596.4560546875,0.0,2596.4560546875,100,complete
E4,weak_prior,bedroom,bedroom,matched,full,100,28.88379395044064,4.1271586296915626,37.46789188440266,0.8569194942712783,0.09117580023798767,0.9585878252983093,0.13023814491927624,0.08244601520601368,0.4757117033004761,289.9847187133201,0.3986294459343428,290.6462017429949,2596.4560546875,0.0,2596.4560546875,100,complete


## Interpretation limits

Inspect completion counts before comparing methods. Smoke budgets and pilot samples are not the full protocol.
Different images, crop/noise/mask conventions, scheduler, TopK, Adam details, DPS guidance, precision, software, and 500/1000 iteration ambiguity can explain deviations from Table 3.
LPIPS lower is better; positive reproduced-minus-paper LPIPS differences indicate worse perceptual scores.
These outputs alone cannot establish that the independent implementation matches the original code.