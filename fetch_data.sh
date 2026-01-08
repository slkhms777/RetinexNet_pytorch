mkdir -p dataset
wget -O dataset/lol_dataset.zip "https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip"
unzip -o dataset/lol_dataset.zip -d lol-dataset
rm dataset/lol_dataset.zip
# Remove unnecessary system files
find dataset/lol_dataset -name ".DS_Store" -delete