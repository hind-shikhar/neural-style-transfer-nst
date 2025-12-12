import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import gradio as gr

class StyleTransfer:
    def __init__(self, content_path, style_path, image_size=400):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self.vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(self.device).eval()
        for param in self.vgg.parameters():
            param.requires_grad_(False)

        self.content_layer = ['conv_4']
        self.style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']
        self.style_weights = {layer: 0.2 for layer in self.style_layers}
        self.content_weight = 1
        self.style_weight = 1e7

        self.content_image = self.load_image(content_path)
        self.style_image = self.load_image(style_path)
        self.target = self.content_image.clone().requires_grad_(True).to(self.device)

    def load_image(self, image_path):
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image)[:3, :, :].unsqueeze(0)
        return image.to(self.device)

    def im_convert(self, tensor):
        image = tensor.to('cpu').clone().detach().squeeze(0)
        image = image * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = image + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        image = image.clamp_(0, 1)
        return transforms.ToPILImage()(image)

    def get_features(self, image):
        features = {}
        x = image
        i = 0
        for name, layer in self.vgg.named_children():
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                i += 1
                name = f'conv_{i}'
                if name in self.content_layer or name in self.style_layers:
                    features[name] = x
        return features

    def gram_matrix(self, tensor):
        _, d, h, w = tensor.size()
        tensor = tensor.view(d, h * w)
        gram = torch.mm(tensor, tensor.t())
        return gram / (d * h * w)

    def train(self, steps=300, show_every=50):
        opt = torch.optim.LBFGS([self.target])
        content_features = self.get_features(self.content_image)
        style_features = self.get_features(self.style_image)
        style_grams = {layer: self.gram_matrix(style_features[layer]) for layer in self.style_layers}

        run = [0]

        def closure():
            opt.zero_grad()
            target_features = self.get_features(self.target)
            content_loss = torch.mean((target_features['conv_4'] - content_features['conv_4']) ** 2)

            style_loss = 0
            for layer in self.style_layers:
                target_feature = target_features[layer]
                target_gram = self.gram_matrix(target_feature)
                style_gram = style_grams[layer]
                style_loss += self.style_weights[layer] * torch.mean((target_gram - style_gram) ** 2)

            total_loss = self.content_weight * content_loss + self.style_weight * style_loss
            total_loss.backward()
            run[0] += 1
            if run[0] % show_every == 0:
                print(f"Step [{run[0]}/{steps}], Loss: {total_loss.item()}")
            return total_loss

        while run[0] <= steps:
            opt.step(closure)

        return self.target

def run_style_transfer(content_image, style_image):
    st = StyleTransfer(content_image, style_image)
    result = st.train(steps=200)
    output_image = st.im_convert(result)
    return output_image

demo = gr.Interface(
    fn=run_style_transfer,
    inputs=[
        gr.Image(type="filepath", label="Upload Content Image"),
        gr.Image(type="filepath", label="Upload Style Image"),
    ],
    outputs=gr.Image(label="Stylized Output"),
    title="🎨 Neural Style Transfer",
    description="Upload a content image and a style image to generate a stylized result."
)

if __name__ == "__main__":
    demo.launch()
# import os
# import glob
# import shutil

# import torch
# from torch import nn
# from torchvision import models, transforms
# from PIL import Image
# import gradio as gr

# from faster_whisper import WhisperModel
# from simple_image_download import simple_image_download as simp
# from nsfw_image_detector import NSFWDetector

# class StyleTransfer:
#     def __init__(self, content_path, style_path, image_size=400):
#         self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
#         self.image_size = image_size
#         self.transform = transforms.Compose([
#             transforms.Resize((image_size, image_size)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                                  std=[0.229, 0.224, 0.225])
#         ])
#         self.vgg = models.vgg19(
#             weights=models.VGG19_Weights.DEFAULT
#         ).features.to(self.device).eval()

#         for param in self.vgg.parameters():
#             param.requires_grad_(False)

#         self.content_layer = ['conv_4']
#         self.style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']
#         self.style_weights = {layer: 0.2 for layer in self.style_layers}
#         self.content_weight = 1
#         self.style_weight = 1e7

#         self.content_image = self.load_image(content_path)
#         self.style_image = self.load_image(style_path)
#         self.target = self.content_image.clone().requires_grad_(True).to(self.device)

#     def load_image(self, image_path):
#         image = Image.open(image_path).convert('RGB')
#         image = self.transform(image)[:3, :, :].unsqueeze(0)
#         return image.to(self.device)

#     def im_convert(self, tensor):
#         image = tensor.to('cpu').clone().detach().squeeze(0)
#         image = image * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
#         image = image + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
#         image = image.clamp_(0, 1)
#         return transforms.ToPILImage()(image)

#     def get_features(self, image):
#         features = {}
#         x = image
#         i = 0
#         for _, layer in self.vgg.named_children():
#             x = layer(x)
#             if isinstance(layer, nn.Conv2d):
#                 i += 1
#                 name = f'conv_{i}'
#                 if name in self.content_layer or name in self.style_layers:
#                     features[name] = x
#         return features

#     def gram_matrix(self, tensor):
#         _, d, h, w = tensor.size()
#         tensor = tensor.view(d, h * w)
#         gram = torch.mm(tensor, tensor.t())
#         return gram / (d * h * w)

#     def train(self, steps=300, show_every=50):
#         opt = torch.optim.LBFGS([self.target])
#         content_features = self.get_features(self.content_image)
#         style_features = self.get_features(self.style_image)
#         style_grams = {
#             layer: self.gram_matrix(style_features[layer])
#             for layer in self.style_layers
#         }

#         run = [0]

#         def closure():
#             opt.zero_grad()
#             target_features = self.get_features(self.target)
#             content_loss = torch.mean(
#                 (target_features['conv_4'] - content_features['conv_4']) ** 2
#             )

#             style_loss = 0
#             for layer in self.style_layers:
#                 target_feature = target_features[layer]
#                 target_gram = self.gram_matrix(target_feature)
#                 style_gram = style_grams[layer]
#                 style_loss += self.style_weights[layer] * torch.mean(
#                     (target_gram - style_gram) ** 2
#                 )

#             total_loss = self.content_weight * content_loss + self.style_weight * style_loss
#             total_loss.backward()
#             run[0] += 1
#             if run[0] % show_every == 0:
#                 print(f"Step [{run[0]}/{steps}], Loss: {total_loss.item():.4f}")
#             return total_loss

#         while run[0] <= steps:
#             opt.step(closure)

#         return self.target


# def run_style_transfer(content_image_path, style_image_path):
#     st = StyleTransfer(content_image_path, style_image_path)
#     result = st.train(steps=200)
#     output_image = st.im_convert(result)
#     return output_image

# stt_device = "cuda" if torch.cuda.is_available() else "cpu"
# stt_model = WhisperModel("tiny", device=stt_device)


# def speech_to_text(audio_path: str) -> str:
#     """
#     Convert recorded speech (audio file) to text.
#     """
#     segments, _ = stt_model.transcribe(audio_path)
#     text = " ".join(segment.text for segment in segments).strip()
#     print(f"[STT] {audio_path} -> {text}")
#     return text

# nsfw_detector = NSFWDetector()  


# def is_safe_image(img_path: str) -> bool:
#     img = Image.open(img_path).convert("RGB")
#     return not nsfw_detector.is_nsfw(img)



# downloader = simp.simple_image_download()
# downloader.directory = "simple_images"  


# def center_crop_and_resize(src_path: str, dst_path: str, target_size: int = 512):

#     img = Image.open(src_path).convert("RGB")
#     w, h = img.size
#     side = min(w, h)
#     left = (w - side) // 2
#     top = (h - side) // 2
#     right = left + side
#     bottom = top + side

#     img = img.crop((left, top, right, bottom))
#     img = img.resize((target_size, target_size), Image.LANCZOS)
#     img.save(dst_path, format="JPEG")
#     print(f"[PREPROCESS] {src_path} -> {dst_path} ({target_size}x{target_size})")


# def fetch_image_from_description(description: str,
#                                  save_path: str,
#                                  num_candidates: int = 5) -> str:
  
#     print(f"[GOOGLE FETCH] Searching for: '{description}'")

#     downloader.download(description, limit=num_candidates)

#     download_dir = os.path.join(downloader.directory, description)
#     if not os.path.isdir(download_dir):
#         raise RuntimeError(f"No download directory found for query: {description}")

#     image_files = []
#     for ext in ("*.jpg", "*.jpeg", "*.png"):
#         image_files.extend(glob.glob(os.path.join(download_dir, ext)))

#     if not image_files:
#         raise RuntimeError(f"No images downloaded for query: {description}")

#     print(f"[GOOGLE FETCH] Downloaded {len(image_files)} images for '{description}'")

#     best_file = None
#     best_res = -1

#     for path in image_files:
#         try:
#             if not is_safe_image(path):
#                 print(f"[NSFW FILTER] Skipping NSFW image: {path}")
#                 continue
#             with Image.open(path) as img:
#                 w, h = img.size
#                 res = w * h 

#             if res > best_res:
#                 best_res = res
#                 best_file = path

#         except Exception as e:
#             print(f"[WARN] Failed to process {path}: {e}")
#             continue

#     if best_file is None:
#         raise RuntimeError(
#             f"All {len(image_files)} images for '{description}' were NSFW or unreadable."
#         )

#     center_crop_and_resize(best_file, save_path, target_size=512)
#     print(f"[GOOGLE FETCH] Selected best image: {best_file} -> {save_path}")
#     return save_path

# def run_style_transfer_from_speech(content_audio_path, style_audio_path):
#     content_desc = speech_to_text(content_audio_path)
#     style_desc = speech_to_text(style_audio_path)

#     if not content_desc:
#         raise RuntimeError("Content description (speech) is empty.")
#     if not style_desc:
#         raise RuntimeError("Style description (speech) is empty.")
#     content_img_path = "content_from_voice.jpg"
#     style_img_path = "style_from_voice.jpg"

#     fetch_image_from_description(content_desc, content_img_path, num_candidates=5)
#     fetch_image_from_description(style_desc, style_img_path, num_candidates=5)

#     output_image = run_style_transfer(content_img_path, style_img_path)
#     return output_image

# with gr.Blocks() as demo:
#     gr.Markdown("# 🎨 Neural Style Transfer (Images + Voice)")
#     gr.Markdown(
#         "Choose either:\n"
#         "- **Upload images** for content & style\n"
#         "- **Or speak descriptions** "
#     )

#     with gr.Tab("🖼 Upload Images"):
#         content_in = gr.Image(
#             type="filepath",
#             label="Upload Content Image"
#         )
#         style_in = gr.Image(
#             type="filepath",
#             label="Upload Style Image"
#         )
#         run_btn = gr.Button("Run Style Transfer")
#         output_img = gr.Image(label="Stylized Output")

#         run_btn.click(
#             fn=run_style_transfer,
#             inputs=[content_in, style_in],
#             outputs=output_img
#         )

#     with gr.Tab("🎙 Describe with Voice"):
#         gr.Markdown(
#             "1. Speak the **content** description (e.g. *\"a busy city street at night\"*)\n"
#             "2. Speak the **style** description (e.g. *\"in the style of Van Gogh\"*)"
#         )

#         content_audio = gr.Audio(
#             sources=["microphone"],
#             type="filepath",
#             label="Speak Content Description"
#         )
#         style_audio = gr.Audio(
#             sources=["microphone"],
#             type="filepath",
#             label="Speak Style Description"
#         )

#         run_voice_btn = gr.Button("Generate from Speech")
#         output_voice_img = gr.Image(label="Stylized Output (from Speech)")

#         run_voice_btn.click(
#             fn=run_style_transfer_from_speech,
#             inputs=[content_audio, style_audio],
#             outputs=output_voice_img
#         )

# if __name__ == "__main__":
#     demo.launch()
