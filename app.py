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
