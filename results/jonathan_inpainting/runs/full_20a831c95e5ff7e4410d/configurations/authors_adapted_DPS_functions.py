def ddpm_step(model_output, img, i, ddpm_steps, beta, alpha, alpha_cumprod, device):
    """Perform one DDPM denoising step."""
    curr_step = ddpm_steps[i]
    beta_curr = beta[curr_step]
    alpha_curr = alpha[curr_step]
    alpha_cumprod_curr = alpha_cumprod[curr_step]

    if i == len(ddpm_steps) - 1:
        alpha_cumprod_prev = torch.tensor(1.0, device=device)
    else:
        alpha_cumprod_prev = alpha_cumprod[curr_step - 1]

    ##### Formula (15) #####
    predicted_x0 = (img - torch.sqrt(1.0 - alpha_cumprod_curr) * model_output) / torch.sqrt(
        alpha_cumprod_curr)
    predicted_x0 = predicted_x0.clamp(min=-1.0, max=1.0)

    ##### Formula (7) ######
    img = (torch.sqrt(alpha_cumprod_prev) * beta_curr) / (
                1 - alpha_cumprod_curr) * predicted_x0 + (
                                torch.sqrt(alpha_curr) * (1 - alpha_cumprod_prev)) / (
                                1 - alpha_cumprod_curr) * img
    ########################

    sigma = torch.sqrt(beta_curr)
    if i != len(ddpm_steps) - 1:
        rand_noise = torch.randn_like(img, device=device)
        img += rand_noise * sigma

    return img, predicted_x0

def process_image(ref_img_path, model, forward_op, noise_model, mask_3ch, 
                  config, device, recon_save_path, measurement_save_path,
                  beta, alpha, alpha_cumprod, ddpm_steps, op_inpainting,
                  loss_lpips, loss_psnr, loss_ssim, seed, external_measurement):
    """Process a single image."""
    
    ref_tensor = torch.zeros_like(external_measurement, device=device)
    set_seed(seed)
    measurement = external_measurement.detach().clone().to(device)

    # Get algorithm parameters
    algo_config = config.get('dps_algo', {})
    scale = algo_config.get('scale', 0.5)
    num_inference_steps = len(ddpm_steps)
    img = torch.randn_like(ref_tensor).to(device)
    
    ref_01 = ((ref_tensor + 1) / 2).clamp(0, 1)
    
    pbar = tqdm(list(range(num_inference_steps)), 
                desc="DPS", ncols=130)
    
    for idx in pbar:
        img = img.requires_grad_()
        model_output = model(img, ddpm_steps[idx]).sample
        
        pred_x_t, pred_x_start = ddpm_step(model_output, img, idx, ddpm_steps, 
                                           beta, alpha, alpha_cumprod, device)
        
        # Compute gradient
        if op_inpainting:
            difference = measurement - forward_op.forward(pred_x_start, mask=mask_3ch)
        else:
            difference = measurement - forward_op.forward(pred_x_start)
        
        norm = torch.linalg.norm(difference)
        norm_grad = torch.autograd.grad(outputs=norm, inputs=img)[0]
        
        pred_x_t -= norm_grad * scale
        img = pred_x_t.detach_()
        
        pbar.set_postfix({'distance': norm.item()}, refresh=False)

    return img
