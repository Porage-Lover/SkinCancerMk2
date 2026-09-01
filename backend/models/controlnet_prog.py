import torch

def get_prognosis_pipeline():
    """
    Dynamically loads the StableDiffusionControlNetInpaintPipeline and IP-Adapter.
    MUST be lazy-loaded due to 24GB unified memory limits on M4 Pro.
    """
    from diffusers import StableDiffusionControlNetInpaintPipeline, ControlNetModel

    if torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    elif torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_inpaint", 
        torch_dtype=dtype
    )

    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None
    )
    
    # Load IP-Adapter to preserve lesion texture
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
    pipe.set_ip_adapter_scale(0.7) 
    
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    
    return pipe
