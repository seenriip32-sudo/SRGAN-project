from PIL import Image
from pathlib import Path
Hr_folder="C:\\Users\\Datis\\Downloads\\div2k\\DIV2K_train_LR_bicubic\\HR"
Lr_folder="C:\\Users\\Datis\\Downloads\\div2k\\DIV2K_train_LR_bicubic\\LR"
Hr_output_folder = "C:\\Users\\Datis\\Downloads\\div2k\\DIV2K_train_LR_bicubic\\HR_cropped"
        
def create_lrdataset( hr_folder,lr_folder, hr_out_folder,downscale=4, hr_crop_size=128)  :  
        hr_path=Path(hr_folder)
        lr_path=Path(lr_folder)
        hr_output_path=Path(hr_out_folder)
        lr_path.mkdir(parents=True, exist_ok=True)
        hr_output_path.mkdir(parents=True, exist_ok=True)
        allowed_extentions={'.png','.jpg','.jpeg'}
        image_files=sorted([f for f in hr_path.iterdir() if f.suffix.lower() in allowed_extentions])
        for  image_path in image_files:
            with Image.open(image_path) as img:
               img.load()
               if img.mode != "RGB":
                  img = img.convert("RGB")
            
                
        #Now we crop the high-res images
            hr_cropped = img.resize(( hr_crop_size, hr_crop_size),resample=Image.Resampling.BICUBIC)
            file_name=image_path.name
        
            #Now we save the high-res output images
            
            hr_save_path = hr_output_path / file_name
            hr_cropped.save(hr_save_path)

            #crop the low-res images

            lr_w, lr_h = hr_crop_size // downscale , hr_crop_size// downscale
            image_lr = img.resize((lr_w, lr_h), resample=Image.Resampling.BICUBIC)

        #Now we save the images 
        
            lr_filename = f"{image_path.stem}{image_path.suffix}"
            save_path= lr_path / lr_filename
            image_lr.save(save_path)
create_lrdataset(Hr_folder, Lr_folder,Hr_output_folder ,downscale=4, hr_crop_size=128)    
