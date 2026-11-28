#Import demanded libraries
from pathlib import Path 
from PIL import Image
import numpy as np 
import os 
from keras.layers import Lambda
import matplotlib.pyplot as plt
from keras.applications import VGG19
from keras.applications.vgg19 import preprocess_input
from keras.layers import Input ,Dense,  Flatten
from keras.losses import MeanAbsoluteError
from keras.optimizers import Adam 
from keras.layers import BatchNormalization, Add, PReLU, LeakyReLU
from keras.models import Model
from keras.layers import UpSampling2D, Conv2D
from Make_a_pair import make_a_batch_pair

class SRGAN:
    
    
    def __init__(self):
        self.channels= 3
        self.lr_height=32
        self.hr_height=128
        self.lr_width=32
        self.hr_width=128
        self.hr_shape=(self.hr_height ,self.hr_width, self.channels)   
        self.lr_shape=(self.lr_height, self.lr_width,self.channels)
        self.Hr_folder="C:\\Users\\Datis\\Downloads\\div2k\\DIV2K_train_LR_bicubic\\HR_cropped"
        self.Lr_folder="C:\\Users\\Datis\\Downloads\\div2k\\DIV2K_train_LR_bicubic\\LR"
        self.test_path=Path("C:\\Users\\Datis\\OneDrive\\Pictures\\Test")
        self.hr_path=Path(self.Hr_folder)
        self.lr_path=Path(self.Lr_folder)
        self.hr_path_list = sorted(list(self.hr_path.glob("*.png")))
        self.lr_path_list = sorted(list(self.lr_path.glob("*.png")))
        
        d_optimizer=Adam(0.0002, 0.5)  
        g_optimizer=Adam(0.0002, 0.5) 
        # We use a pre-trained VGG19 to exctract image features from high-res images and try 
        # to compile the diffrence between high-res image features and high-re-fake images by MSE to 
        # minimize the difference    
         
        self.vgg19=self.build_vgg()
        self.vgg19.trainable=False

        #calculating the output of Discriminator

        self.disc_patch = (1,)
        
        #number of discriminator and generator filter

        self.df= 64 
        self.gf= 64 

        #number of residual blocks according to the paper

        self.number_of_residual_blocks=15

        #the generator instance

        self.generator=self.build_image_generator()

        # Build and compile the discriminator
        self.discriminator= self.build_discriminator()
        self.discriminator.compile(loss='mse', optimizer=d_optimizer, metrics=['accuracy'])

        #high-resolution and low-resolution images

        image_hr = Input(shape=self.hr_shape) 
        image_lr = Input(shape=self.lr_shape)

        #We generate high-res fake images

        fake_hr=self.generator(image_lr)

        #features exctracted from fake images
        fake_hr_vgg19 = Lambda(lambda x: preprocess_input((x + 1.0) * 127.5))(fake_hr)
        fake_features=self.vgg19(fake_hr_vgg19)


        self.discriminator.trainable=False

        #Now we evaluate how authentic the generated image is 

        authentification= self.discriminator(fake_hr)

        #Now we start to train the discriminator 
        
        self.combined = Model([image_lr, image_hr], [authentification, fake_features, fake_hr]) 
        self.combined.compile (loss=['mse','mse', 'mae'],
                               loss_weights=[1e-3, 1.0 , 0.1],
                               optimizer=g_optimizer)
    def vgg19_preprocessing(self, images):
         images=(images +1) * 127.5
         images=preprocess_input(images)
         return images
    def build_vgg(self) :
            vgg19=VGG19(weights='imagenet',include_top=False,  input_shape=self.hr_shape)   
            vgg19.trainable=False
            vgg19_output = vgg19.get_layer("block4_conv4").output
            return Model(vgg19.input, vgg19_output)

    
    def build_image_generator(self):
        # we build the image generator according to the architecture provided in the original paper

        def residual_block(layer_input, filters) :  
           d = Conv2D(filters, kernel_size=3, strides=1, padding='same')(layer_input)
           d = BatchNormalization(momentum=0.8)(d)
           d=PReLU(shared_axes=[1,2])(d)
           d = Conv2D(filters, kernel_size=3, strides=1, padding='same')(d)
           d = BatchNormalization(momentum=0.8)(d)
           d =Add()([d, layer_input])
           return d
        def deconv2d(layer_input):
            #the block after ResNet
            u = UpSampling2D(size=2)(layer_input)
            u = Conv2D(64, kernel_size=3, strides=(1,1), padding='same')(u)
            u = PReLU(shared_axes=[1,2])(u)
            return u
        
        #Now according to the paper, we elaborate the pre-ResNet architecture

        image_lr= Input(shape=self.lr_shape)   
        c1 = Conv2D(64, kernel_size=9, strides=1, padding='same')(image_lr)
        c1 = PReLU(shared_axes=[1,2])(c1)

        #Now we propagate that through ResNet
        r = residual_block(c1, self.gf)
        
        for _ in range(self.number_of_residual_blocks):
            r = residual_block(r, self.gf )
            
        #Now according to the architecture proposed, we do the post-trained part
        
        c2 = Conv2D(64, kernel_size=3, strides=1, padding='same')(r)
        c2 = BatchNormalization(momentum=0.8)(c2)
        c2 = Add()([c2, c1])
        
        #Now we propagate the results to the rest of the architecture 
        
        u1 = deconv2d(c2)
        u2 = deconv2d(u1)

        #Now we generate the photo with high resolution

        image_generated_hr = Conv2D(self.channels, kernel_size=9, strides=1, padding='same', activation='tanh')(u2)
        return Model(image_lr, image_generated_hr)

    def build_discriminator(self):
        def discriminator_block(layer_input, filters, strides=1, condition=True):
              
              #Now we define the layers according to the paper

              d=Conv2D(filters,kernel_size=3, strides=strides, padding='same')(layer_input)
              
              if condition:
                   d=BatchNormalization(momentum=0.8)(d)
              d= LeakyReLU(negative_slope=0.2)(d)     
              return d    
        #The input block
        d0=Input(shape=self.hr_shape)
        d1= discriminator_block(d0, self.df,strides=1 ,condition=False)
        d2= discriminator_block(d1, self.df, strides=2)
        d3= discriminator_block(d2, self.df*2,strides=1)
        d4= discriminator_block(d3, self.df*2, strides=2 )
        d5= discriminator_block(d4, self.df*4,strides=1)
        d6= discriminator_block(d5, self.df*4, strides=2)
        d7= discriminator_block(d6, self.df*8,strides=1)
        d8= discriminator_block(d7, self.df*8, strides=2)
        d9=Flatten()(d8)
        d10=Dense(1024)(d9)
        d11=Dense(64)(d10)
        d12=Dense(4)(d11)
        d13 = LeakyReLU(negative_slope=0.2)(d12)
        authentification = Dense(1)(d13)
        return Model(d0, authentification)



    def training_model(self, epochs, batch_size=32, sample_interval=20):

        #Now the train the discriminator
        steps= len(self.hr_path_list)//batch_size
        for epoch in range(epochs):
         for step in range(steps):
         
            batch_hr, batch_lr=make_a_batch_pair(self.hr_path_list ,self.lr_path_list, batch_size=batch_size, is_training=True)
            fake_hr= self.generator.predict(batch_lr)

            authentic = np.ones((batch_size,)+self.disc_patch)
            fake = np.zeros((batch_size,)+self.disc_patch)
            #NOw we train the discriminator
            discriminator_loss_real=self.discriminator.train_on_batch(batch_hr, authentic)
            discriminator_loss_fake=self.discriminator.train_on_batch(fake_hr, fake)
            total_discriminator_loss= 0.5  * np.add(discriminator_loss_real,discriminator_loss_fake)


            # The generators want the discriminators to label the generated images as real
            authentic= np.ones((batch_size,)+self.disc_patch)

            # Extract ground truth image features using pre-trained VGG19 model
            batch_hr_vgg19 = preprocess_input((batch_hr + 1.0) * 127.5)
            image_features = self.vgg19.predict(batch_hr_vgg19)

            # Train the generaters
            g_loss = self.combined.train_on_batch([batch_lr, batch_hr], [authentic, image_features, batch_hr])             
                
            #  At  interval, we save generated image samples
            if epoch % sample_interval == 0:
             self.sample_images(epoch)

        
    def sample_images(self, epoch):
        
        save_dir = "C:\\Users\\Datis\\Downloads\\The Saved Imges At Intervals"
        os.makedirs("C:\\Users\\Datis\\Downloads\\The Saved Imges At Intervals", exist_ok=True)
        batch_hr, batch_lr=make_a_batch_pair(self.hr_path_list,self.lr_path_list, batch_size=2, is_training=False)
        fake_hr=self.generator.predict(batch_lr)
        #Now due to tanh activation in the last layer, we rescale the images to be able to be shown by matplotlib

        batch_lr = (0.5 * batch_lr) + 0.5
        fake_hr = (0.5 * fake_hr) + 0.5
        batch_hr = (0.5 * batch_hr) + 0.5
        figure , axs= plt.subplots(2,3, figsize=(12,6))
        for i in range(2):
                axs[i, 0].imshow(np.clip(batch_lr[i], 0, 1))
                axs[i, 0].set_title('Low_Res')
                axs[i, 0].axis("off")
                
                axs[i, 1].imshow(np.clip(fake_hr[i],0,1))
                axs[i, 1].set_title('Generated')
                axs[i, 1].axis('off')

                axs[i, 2].imshow(np.clip(batch_hr[i], 0, 1))
                axs[i, 2].set_title("Original High-Res")
                axs[i, 2].axis("off")
                figure.tight_layout()
                figure.savefig(os.path.join(save_dir,f"sample{epoch}.png"))
                plt.close(figure)    
if __name__ == "__main__": 
    srgan = SRGAN()
    srgan.training_model( epochs=101, batch_size=32, sample_interval=50) 
srgan.generator.save("C:\\Users\\Datis\\Downloads\\srgan_generator.keras")
