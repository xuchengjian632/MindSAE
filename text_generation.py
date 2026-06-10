import torch
import os
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info


cuda_device_count = torch.cuda.device_count()
print("The number of GPU is:", cuda_device_count)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 模型路径（已下载好的权重）
model_path = "pretrain_model/Qwen2.5-VL-7B-Instruct"
print("Loading Qwen2.5-VL-7B-Instruct model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    low_cpu_mem_usage=True
).to(device)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True)


img_directory_training = "/media/siat/disk1/BCI_data/THINGS-EEG/image_set/training_images"
img_directory_test = "/media/siat/disk1/BCI_data/THINGS-EEG/image_set/test_images"


class img_text_data():
    def __init__(self, train=True):
        self.train = train
        self.n_cls = 1654 if train else 200
        self.img, self.class_names = self.load_data()
        self.image_text_encoder(self.img, self.class_names)

    def load_data(self):
        """加载所有图片路径与类别描述"""
        images = []
        class_names = []

        img_directory = img_directory_training if self.train else img_directory_test
        all_folders = [d for d in os.listdir(img_directory) if os.path.isdir(os.path.join(img_directory, d))]
        all_folders.sort()

        for dir in all_folders:
            try:
                idx = dir.index('_')
                description = dir[idx + 1:]
            except ValueError:
                print(f"Skipped: {dir} due to no '_' found.")
                continue
            description = description.replace("_", " ")
            new_description = f"This picture is {description}"
            class_names.append(new_description)

        for folder in all_folders:
            folder_path = os.path.join(img_directory, folder)
            all_images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
            all_images.sort()
            images.extend(os.path.join(folder_path, img) for img in all_images)

        return images, class_names

    def image_text_encoder(self, images, class_names):
        """使用Qwen2.5-VL生成每张图片的caption"""
        batch_size = 20
        print('The length of images is:', len(images))
        print('The length of class_names is:', len(class_names))
        detail_texts = []

        for i in range(0, len(images), batch_size):
            print('----------------------------------------------------------------------------------------------------------')
            print(f'Processing batch {i}/{len(images)}...')
            batch_images = images[i:i + batch_size]

            for img in batch_images:
                try:
                    image = Image.open(img).convert("RGB")
                except Exception as e:
                    print(f"Failed to open image {img}: {e}")
                    continue

                # 构造prompt
                prompt = "You are an image captioning model. Please describe the content of the given image in a single, coherent English paragraph. Do not include bullet points, lists, itemized descriptions, or line breaks. Avoid using symbols such as '-', '•', or numbering like '1.', '2.', etc. Write in smooth, natural sentences that flow together into one paragraph."

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]

                # 准备输入
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)

                # 推理
                with torch.no_grad():
                    generated_ids = model.generate(**inputs, max_new_tokens=200, do_sample=False)
                    generated_ids_trimmed = [
                        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                    ]
                    output_text = processor.batch_decode(
                        generated_ids_trimmed,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False
                    )[0]
                    print("The image caption is: ", output_text)
                    detail_texts.append(output_text)

        #   保存结果
        if self.train:
            with open('./data/detail_caption_train_Qwen2.5-VL.txt', 'w') as f:
                for text in detail_texts:
                    f.write(f"{text}\n")

            with open('./data/class_names_train.txt', 'w') as f:
                for name in class_names:
                    f.write(f"{name}\n")
        else:
            with open('./data/detail_caption_test_Qwen2.5-VL.txt', 'w') as f:
                for text in detail_texts:
                    f.write(f"{text}\n")

            with open('./data/class_names_test.txt', 'w') as f:
                for name in class_names:
                    f.write(f"{name}\n")


if __name__ == "__main__":
    # 可选择训练集或测试集
    train_dataset = img_text_data(train=True)
    # test_dataset = img_text_data(train=False)
