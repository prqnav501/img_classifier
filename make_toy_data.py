import random 
from pathlib import Path
from PIL import Image

root = Path("toy_data")
for split in ["train","val"]:
    for cls in ["cats","dogs"]:
        folder = root/split/cls
        folder.mkdir(parents=True,exist_ok = True)
        for i in range (15):
            r=random.randint(150,255) if cls == "cats" else random.randint(0,100)
            b=random.randint(0,100) if cls=="cats" else random.randint(150,255)
            g=random.randint(50,180)
            Image.new("RGB", (224, 224), (r, g, b)).save(folder / f"{i}.jpg")   
print ("created toy data")

        