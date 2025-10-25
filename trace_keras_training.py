import os
from os import path, makedirs
import matplotlib.pyplot as plt
import io
import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.utils import register_keras_serializable
from keras import applications
import pandas as pd

def Res_Plot_Test_Save(Foldr_save_Plot, model, name, save_to_files=False):
    print("(Foldr_save_Plot, model, name, save_to_files=False)")
    df = pd.read_csv(os.path.join(Foldr_save_Plot, name + "_loss_val_acc.csv"))
    sorted_df = df.drop_duplicates(subset='epoch').sort_values(by='epoch')

    acc = list(sorted_df['accuracy'])

    val_acc = list(sorted_df['val_accuracy'])
    loss = list(sorted_df['loss'])
    val_loss = list(sorted_df['val_loss'])

    currnet_folder=Foldr_save_Plot
    if save_to_files:

        if not os.path.exists(Foldr_save_Plot):
            makedirs(Foldr_save_Plot)

        """if not os.path.exists(currnet_folder):
            makedirs(currnet_folder)"""

          # Create a string buffer to capture the printed output
        buffer = io.StringIO()

            # Print the model summary to the buffer
        model.summary(print_fn=lambda x: buffer.write(x + '\n'))

            # Save the buffer content to a file
        with open(os.path.join(currnet_folder, f"{name}_architecture.txt"), "w") as f:
            f.write(buffer.getvalue())

    print(f"{name} model accuracy and Loss")



    plt.plot(sorted_df['epoch'], sorted_df['val_accuracy'], label="val_accuracy")
    plt.plot(sorted_df['epoch'], sorted_df['accuracy'], label="train_accuracy")
    plt.title(f'{name} Training and Validation accurarcy');
    plt.legend();

    if save_to_files:
        # Specify the file path
        file_path = os.path.join(currnet_folder, f"{name}_Train_vali_accuracy.png")
        # Save the plot
        plt.savefig(file_path)
    #Train and validation loss
    plt.close()

    plt.plot(sorted_df['epoch'], sorted_df['val_loss'], label="val_loss")
    plt.plot(sorted_df['epoch'], sorted_df['loss'], label='Training loss')

    plt.title(f'{name} Training and Validation loss');
    plt.legend();
    if save_to_files:
        # Specify the file path
        file_path = os.path.join(currnet_folder, f"{name}_Train_val_loss.png")
        # Save the plot
        plt.savefig(file_path)
    plt.close()
    scores = val_acc[-1] #['val_accuracy']
    #model.evaluate(tst_set, steps=100)
    print(f"{name} Last  model accuracy {scores}")
    if save_to_files:

        with open(os.path.join(currnet_folder, f"Exp_details.txt"), "a") as file:
            # Write the output to the file
            file.write((f"\n{name} Test Accuracy: {scores*100}\n"))
    i=0
    this_clasfier_arch=[]
    for m in model.layers:
        if hasattr(m, 'output_shape'):
          this_clasfier_arch.append(str([m.name, m.output_shape]))
        else:
          this_clasfier_arch.append(str([m.name]))

        if i>1 and hasattr(m, 'layers'):
            for mm in m.layers:

                if hasattr(mm, 'output_shape'):
                  this_clasfier_arch.append(str([mm.name, mm.output_shape]))
                else:
                  this_clasfier_arch.append(str([mm.name]))
        i+=1

    opt_conf=str(model.optimizer.get_config()['name'])+"_Depth: "+str(i-6)
    
    return val_acc, opt_conf ,this_clasfier_arch


def get_base_model(model_name, image_size):
    if os.getcwd()=='/kaggle/working':
        if model_name:
            if selcted_models[model_name]:
                return  hub.KerasLayer(selcted_models[model_name],
                                       trainable=true_if_trainable,
                                       input_shape=[None, image_size] )
    else:
        if model_name== "Inception-v4":
            print("get_base_model", model_name)
            return applications.InceptionResNetV2(include_top=False,weights="imagenet",input_shape=image_size)
        elif model_name== 'ResNet152':
            return applications.resnet.ResNet152(include_top=False, weights='imagenet',  input_shape=image_size)
        elif model_name== 'VGG16':
            return applications.vgg16.VGG16(include_top=False, weights='imagenet',  input_shape=image_size)
        elif model_name== 'VGG19':
            return applications.vgg19.VGG19(include_top=False, weights='imagenet',  input_shape=image_size)

        elif model_name== 'MobileNetV3Large':
            return applications.mobilenet_v3.MobileNetV3Large(input_shape=image_size,  include_top=False, weights='imagenet', include_preprocessing=True)
        elif model_name== "Xception":
            return applications.xception.Xception(include_top=False, weights='imagenet', input_shape=image_size, pooling=None)
        elif model_name== "EfficientNetV2":
            return applications.EfficientNetV2B0(include_top=False, weights='imagenet',  input_shape=image_size)
        elif model_name=="DenseNet121":
            return applications.densenet.DenseNet121(include_top=False, weights='imagenet',  input_shape=image_size)


def get_checkpoints(This_path_checkpoints):  
  checkpoints=[]
  min_los=100000
  max_acc=0

  files = [ff for ff in os.listdir(This_path_checkpoints) if ff.endswith('.keras')]
  if files:
    print("Checkpints exists")
    sorted_files = sorted(sorted(files), key=lambda x: float(x.split('_')[2]) , reverse=True)

    for i, dd in enumerate(sorted_files):
      if not dd.endswith('.keras'):
        continue
      elif (i > 3) and ((float(dd.split('_')[1].split('=')[1]) > min_los ) or (float(dd.split('_')[3].split('=')[1].split('.keras')[0]))< max_acc):
        print("Deleting  : ", dd)
        os.remove (path.join(This_path_checkpoints,dd))

      else:
        print("Kepping  : ", dd)
        checkpoints.append(dd)
        min_los = min(min_los, float(dd.split('_')[1].split('=')[1]))
        max_acc = max(max_acc, float(dd.split('_')[3].split('=')[1].split('.keras')[0]))
  else:
    print("no checkpoints foound in , ", This_path_checkpoints)      

  return checkpoints








@register_keras_serializable()
class MaskMaxDepth(Layer):
  def call(self, x):
    max_vals = tf.reduce_max(x, axis=3, keepdims=True)
    mask = tf.equal(x, max_vals)
    mask = tf.cast(mask, dtype=tf.float32)
    x = x * mask

    return x


@register_keras_serializable()
class MyMaskLayer(Layer):
  def call(self, x):
    max_vals = tf.reduce_max(x, axis=3, keepdims=True)
    mask = tf.equal(x, max_vals)
    mask = tf.cast(mask, dtype=tf.float32)
    x = x * mask

    return x



@register_keras_serializable()
class MultiplyTask1Layer(Layer):
    def __init__(self, crop_to_class_hot, crop_names, batch, **kwargs):
        super(MultiplyTask1Layer, self).__init__(**kwargs)
        self.crop_to_class_hot = crop_to_class_hot
        self.crop_names = crop_names
        self.batch = batch

    def compute_output_shape(self, input_shape):
      # If compute_output_shape_function is not provided, infer output shape from the call function
      output_shape = input_shape #self.call(tf.zeros(input_shape))
      return output_shape #.shape

    def call(self, x_task1, x):
        BS = x.shape[0]
        try:
          crop_type_bs = tf.gather(tf.constant(list(self.crop_names.keys())),tf.argmax(x_task1, axis=1), axis=0)
          one_hot_cod = tf.cast(tf.equal(tf.constant(self.crop_to_class_hot), tf.reshape(crop_type_bs, (BS, 1))), dtype=tf.int32)
          one_hot_cod = tf.cast(one_hot_cod,dtype=tf.float32)
          #one_hot_cod = 2*one_hot_cod -1
          x = tf.multiply(one_hot_cod  , x)
          return x
        except KeyError as e:
          tf.print("KeyError: Check if crop_names contains the expected keys.", e)
          raise e
        except Exception as e:
          tf.print("Exception encountered:", e)
          raise e


    def get_config(self):
        config = super(MultiplyTask1Layer, self).get_config()
        config.update({
            'crop_to_class_hot': self.crop_to_class_hot,
            'crop_names': self.crop_names,
            'batch': self.batch
        })
        return config