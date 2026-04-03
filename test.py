import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from fastai.vision.all import *

def main():
	# Caminho do dataset
	path = Path('E:/datasets/indian-birds/Birds_25')

	# Criar o DataBlock
	dls = DataBlock(
		blocks=(ImageBlock, CategoryBlock),
		get_items=get_image_files,
		splitter=GrandparentSplitter(train_name='train', valid_name='valid'),
		get_y=parent_label,
		item_tfms=Resize(224),
		batch_tfms=aug_transforms()
		).dataloaders(path, bs=32)
	learn = vision_learner(dls, resnet18, metrics=error_rate)
	learn.load('indian_birds_model')
	img = PILImage.create('E:/Downloads/test.jpg')
	pred, idx, probs = learn.predict(img)

	print(f"Espécie prevista: {pred}")
	print(f"Confiança: {probs[idx]:.2%}")

if __name__ == '__main__':
	main()