from pathlib import Path
from PIL import Image
import numpy as np 
HR_PATH = "C:\\Users\\Datis\\Downloads\\div2k\\DIV2K_train_LR_bicubic\\HR_cropped"
LR_PATH = "C:\\Users\\Datis\\Downloads\\div2k\\DIV2K_train_LR_bicubic\\LR"
hr_path=Path(HR_PATH)
lr_path=Path(LR_PATH)
hr_path_list = sorted(list(hr_path.rglob("*.png")))
lr_path_list = sorted(list(lr_path.rglob("*.png")))
def make_a_batch_pair (hr_path_list, lr_path_list, batch_size=32, is_training=False):
    indices = np.random.choice(len(hr_path_list), size=batch_size, replace=False)
    batch_hr=[]
    batch_lr=[]
    for idx in indices:
      hr_image = np.array(Image.open(hr_path_list[idx]).convert("RGB"),dtype=np.float32)
      lr_image = np.array(Image.open(lr_path_list[idx]).convert("RGB"),dtype=np.float32)

    #Now we Normalize the numpy arrays to be albe to train them

      hr_image = (hr_image / 127.5) - 1.0
      lr_image = (lr_image / 127.5) - 1.0
      if is_training and np.random.random()>0.5:
        hr_image = np.fliplr(hr_image)
        lr_image = np.fliplr(lr_image)
      batch_hr.append(hr_image)
      batch_lr.append(lr_image)  
    batch_hr = np.array(batch_hr, dtype=np.float32)
    batch_lr = np.array(batch_lr, dtype=np.float32)     
    return batch_hr, batch_lr            
