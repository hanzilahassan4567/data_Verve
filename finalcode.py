!pip install -q keras-tuner

import tensorflow as tf
from tensorflow.keras import layers,models
from tensorflow.keras.layers import Dropout,Lambda,Conv2D,MaxPooling2D,Flatten,Dense,BatchNormalization,Activation,GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import keras_tuner as kt
from tensorflow.keras.regularizers import L2
from tensorflow.keras.callbacks import LearningRateScheduler
from tensorflow.keras.models import Sequential
import pandas as pd
import numpy as np
import sklearn as sk
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.applications import ResNet50 
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.resnet import preprocess_input as r_cubed
from tensorflow.keras.applications.efficientnet import preprocess_input as r_squared
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as r_oned

from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split




kl=tf.keras.utils.image_dataset_from_directory(
    "/kaggle/input/datasets/hanzilahassan/projectfinal/balanced_waste_images",
    image_size=(128,128),
    seed=42,
    batch_size=1
)

lk = kl.class_names
save=len(lk)

siz=len(kl)
hg=int(siz*0.70)

x_train=[]
x_test=[]
y_train=[]
y_test=[]


for a,b in kl.take(hg):
  x_train.append(a[0])
  y_train.append(b[0])
  
for c,d in kl.skip(hg).take(siz):
  x_test.append(c[0])
  y_test.append(d[0])


x_train=np.array(x_train)
x_test=np.array(x_test)
y_train=np.array(y_train)
y_test=np.array(y_test)


# for a,b in kl.take(9):
#   aa=a[0]
#   bb=aa.numpy().astype("uint8")
#   label_idx=int(b[0])
#   plt.figure(figsize=(6,6))
#   plt.imshow(bb)
#   plt.title(lk[label_idx])
#   plt.axis("off")
#   plt.show()

# fi,ax=plt.subplots(3,3,figsize=(4,4))
# ax=ax.flatten()
# for i,(a,b) in enumerate(kl.take(9),start=0):
#   aa=a[0]
#   bb=aa.numpy().astype("uint8")
#   cc=int(b[0])  
#   ax[i].imshow(bb)
#   ax[i].set_title(lk[cc],color="black",fontweight="bold")
#   ax[i].axis("off")

# plt.tight_layout()
# plt.show()  

# for a,b in qwer.take(2):
#   print(b)

# augment2027=tf.keras.Sequential([
#     layers.RandomBrightness(0.1),
#     layers.RandomContrast(0.1),
#     layers.RandomFlip("horizontal"),
#     layers.RandomFlip("vertical"),
#     layers.RandomCrop(128,128)
# ])

# x_train,x_test,y_train,y_test=train_test_split(drafta,draftb,shuffle=True,random_state=142442,test_size=0.2)


# def mode1(first2027):
#   a=first2027.Int("units",min_value=10,max_value=40)
#   b=first2027.Float("l2",min_value=0.0001,max_value=0.1)
#   c=first2027.Float("lr",min_value=0.0001,max_value=0.1)

#   model1=Sequential([
#       # augment2027,
#       Conv2D(32,(3,3),activation="relu",input_shape=(128,128,3)),
#       Conv2D(16,(3,3),activation="relu"),
#       Conv2D(10,(3,3),activation="relu"),
#       MaxPooling2D((2,2)),
#       Flatten(),
#       Dense(a,activation="relu",kernel_initializer="he_normal",kernel_regularizer=L2(b)),
#       BatchNormalization(),
#       Dropout(0.2),
#       Dense(a,activation="relu",kernel_regularizer=L2(b),kernel_initializer="he_normal"),
#       BatchNormalization(),
#       Dropout(0.2),
#       Dense(a,activation="relu",kernel_regularizer=L2(b),kernel_initializer="he_normal"),
#       Dropout(0.2),
#       Dense(save,activation="softmax",kernel_initializer="he_normal")
#   ])
   
#   h202=Adam(learning_rate=c)

#   model1.compile(optimizer=h202,loss="sparse_categorical_crossentropy",metrics=["accuracy"])

#   return model1


def mn20(xx,yy):
  return yy*0.97

ut2027=LearningRateScheduler(mn20)

# ok2027=kt.BayesianOptimization(
#       mode1,
#       directory="saveit",
#       max_trials=10,
#       objective="val_accuracy",
#   )

# ok2027.search(
#       x_train,
#       y_train,
#       epochs=10,
#       batch_size=32,
#       callbacks=[ut2027],
#       validation_split=0.2
#   )

# ut=ok2027.get_best_hyperparameters(num_trials=1)
# ut=ut[0]

# best_lr=ut.get("lr")
# best_l2=ut.get("l2")
# best_units=ut.get("units")

best_lr=0.001
best_l2=(0.01)
best_units=32

model1=Sequential([
      # augment2027,
      Conv2D(32,(3,3),activation="relu",input_shape=(128,128,3)),
      Conv2D(16,(3,3),activation="relu"),
      Conv2D(10,(3,3),activation="relu"),
      Conv2D(10,(3,3),activation="relu"),
      Conv2D(10,(3,3),activation="relu"),
      MaxPooling2D((2,2)),
      Flatten(),
      Dense(best_units,activation="relu",kernel_initializer="he_normal",kernel_regularizer=L2(best_l2)),
      BatchNormalization(),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      BatchNormalization(),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      Dense(save,activation="softmax",kernel_initializer="he_normal")
  ])
   
h202=Adam(learning_rate=best_lr)

model1.compile(optimizer=h202,loss="sparse_categorical_crossentropy",metrics=["accuracy"])


model1.fit(x_train,y_train,epochs=30,batch_size=64,callbacks=[ut2027])
# *********************************************************************************************

model2=ResNet50(
   weights="imagenet",
    include_top=False,
    pooling=None
)

model2.trainable=False

# def mode2(first2027):
#   av=first2027.Int("units",min_value=10,max_value=40)
#   bv=first2027.Float("l2",min_value=0.0001,max_value=0.1)
#   cv=first2027.Float("lr",min_value=0.0001,max_value=0.1)

#   mod2=Sequential([
#       # augment2027,
#       Lambda(r_cubed),
#       model2,
#       GlobalAveragePooling2D(),
#       Dense(av,activation="relu",kernel_initializer="he_normal",kernel_regularizer=L2(bv)),
#       BatchNormalization(),
#       Dropout(0.2),
#       Dense(av,activation="relu",kernel_regularizer=L2(bv),kernel_initializer="he_normal"),
#       BatchNormalization(),
#       Dropout(0.2),
#       Dense(av,activation="relu",kernel_regularizer=L2(bv),kernel_initializer="he_normal"),
#       Dropout(0.2),
#       Dense(save,activation="softmax",kernel_initializer="he_normal",kernel_regularizer=L2(bv))
#   ])
   
#   h2027=Adam(learning_rate=cv)

#   mod2.compile(optimizer=h2027,loss="sparse_categorical_crossentropy",metrics=["accuracy"])

#   return mod2




# ok2026=kt.BayesianOptimization(
#       mode2,
#       directory="nowornever",
#       max_trials=10,
#       objective="val_accuracy",
#   )

# ok2026.search(
#       x_train,
#       y_train,
#       epochs=10,
#       batch_size=32,
#       callbacks=[ut2027],
#       validation_split=0.2
#   )

# utt=ok2026.get_best_hyperparameters(num_trials=1)
# utt=utt[0]

# best_lr=utt.get("lr")
# best_l2=utt.get("l2")
# best_units=utt.get("units")

best_lr=0.001
best_l2=(0.01)
best_units=32

mod2=Sequential([
      # augment2027,
    Lambda(r_cubed),
      model2,
      GlobalAveragePooling2D(),
      Dense(best_units,activation="relu",kernel_initializer="he_normal",kernel_regularizer=L2(best_l2)),
      BatchNormalization(),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      BatchNormalization(),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      Dropout(0.2),
      Dense(save,activation="softmax",kernel_initializer="he_normal",kernel_regularizer=L2(best_l2))
])

h2027=Adam(learning_rate=best_lr)

mod2.compile(optimizer=h2027,loss="sparse_categorical_crossentropy",metrics=["accuracy"])


mod2.fit(x_train,y_train,epochs=30,batch_size=64,callbacks=[ut2027])
# ***********************************************************************************************

model3=EfficientNetB0(
    weights="imagenet",
    include_top=False,
    pooling=None
)

model3.trainable=False

# def mode3(first2027):
#   avv=first2027.Int("units",min_value=10,max_value=40)
#   bvv=first2027.Float("l2",min_value=0.0001,max_value=0.1)
#   cvv=first2027.Float("lr",min_value=0.0001,max_value=0.1)

#   mod3=Sequential([
#       # augment2027,
#       Lambda(r_squared),
#       model3,
#       GlobalAveragePooling2D(),
#       Dense(avv,activation="relu",kernel_initializer="he_normal",kernel_regularizer=L2(bvv)),
#       BatchNormalization(),
#       Dropout(0.2),
#       Dense(avv,activation="relu",kernel_regularizer=L2(bvv),kernel_initializer="he_normal"),
#       BatchNormalization(),
#       Dropout(0.2),
#       Dense(avv,activation="relu",kernel_regularizer=L2(bvv),kernel_initializer="he_normal"),
#       Dropout(0.2),
#       Dense(save,activation="softmax",kernel_initializer="he_normal",kernel_regularizer=L2(bvv))
#   ])
   
#   h202707=Adam(learning_rate=cvv)

#   mod3.compile(optimizer=h202707,loss="sparse_categorical_crossentropy",metrics=["accuracy"])

#   return mod3




# ok202606=kt.BayesianOptimization(
#       mode3,
#       directory="okproject",
#       max_trials=10,
#       objective="val_accuracy",
#   )

# ok202606.search(
#       x_train,
#       y_train,
#       epochs=10,
#       batch_size=32,
#       callbacks=[ut2027],
#       validation_split=0.2
#   )

# uttt=ok202606.get_best_hyperparameters(num_trials=1)
# uttt=uttt[0]

# best_lr=uttt.get("lr")
# best_l2=uttt.get("l2")
# best_units=uttt.get("units")
best_lr=0.001
best_l2=(0.01)
best_units=32

mod3=Sequential([
      # augment2027,
      Lambda(r_squared),
      model3,
      GlobalAveragePooling2D(),
      Dense(best_units,activation="relu",kernel_initializer="he_normal",kernel_regularizer=L2(best_l2)),
      BatchNormalization(),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      BatchNormalization(),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      Dropout(0.2),
      Dense(save,activation="softmax",kernel_initializer="he_normal",kernel_regularizer=L2(best_l2))
])

h202707=Adam(learning_rate=best_lr)

mod3.compile(optimizer=h202707,loss="sparse_categorical_crossentropy",metrics=["accuracy"])


mod3.fit(x_train,y_train,epochs=30,batch_size=64,callbacks=[ut2027])
# ********************************************************************************************

model4=MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling=None
)

model4.trainable=False



# def mode4(first2027):
#   avvv=first2027.Int("units",min_value=10,max_value=40)
#   bvvv=first2027.Float("l2",min_value=0.0001,max_value=0.1)
#   cvvv=first2027.Float("lr",min_value=0.0001,max_value=0.1)

#   mod4=Sequential([
#       # augment2027,
#       Lambda(r_oned),
#       model4,
#       GlobalAveragePooling2D(),
#       Dense(avvv,activation="relu",kernel_initializer="he_normal",kernel_regularizer=L2(bvvv)),
#       BatchNormalization(),
#       Dropout(0.2),
#       Dense(avvv,activation="relu",kernel_regularizer=L2(bvvv),kernel_initializer="he_normal"),
#       BatchNormalization(),
#       Dropout(0.2),
#       Dense(avvv,activation="relu",kernel_regularizer=L2(bvvv),kernel_initializer="he_normal"),
#       Dropout(0.2),
#       Dense(save,activation="softmax",kernel_initializer="he_normal",kernel_regularizer=L2(bvvv))
#   ])
   
#   h20270707=Adam(learning_rate=cvv)

#   mod4.compile(optimizer=h20270707,loss="sparse_categorical_crossentropy",metrics=["accuracy"])

#   return mod4




# ok20260606=kt.BayesianOptimization(
#       mode4,
#       directory="okproject21",
#       max_trials=10,
#       objective="val_accuracy",
#   )

# ok20260606.search(
#       x_train,
#       y_train,
#       epochs=10,
#       batch_size=32,
#       callbacks=[ut2027],
#       validation_split=0.2
#   )

# utttt=ok20260606.get_best_hyperparameters(num_trials=1)
# utttt=utttt[0]

# best_lr=utttt.get("lr")
# best_l2=utttt.get("l2")
# best_units=utttt.get("units")

best_lr=0.001
best_l2=(0.01)
best_units=32

mod4=Sequential([
      # augment2027,
      Lambda(r_oned),
      model4,
      GlobalAveragePooling2D(),
      Dense(best_units,activation="relu",kernel_initializer="he_normal",kernel_regularizer=L2(best_l2)),
      BatchNormalization(),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      BatchNormalization(),
      Dropout(0.2),
      Dense(best_units,activation="relu",kernel_regularizer=L2(best_l2),kernel_initializer="he_normal"),
      Dropout(0.2),
      Dense(save,activation="softmax",kernel_initializer="he_normal",kernel_regularizer=L2(best_l2))
])

h20270707=Adam(learning_rate=best_lr)

mod4.compile(optimizer=h20270707,loss="sparse_categorical_crossentropy",metrics=["accuracy"])


mod4.fit(x_train,y_train,epochs=30,batch_size=64,callbacks=[ut2027])
# ************************************************************************************************

ans1=model1.predict(x_test)
ans2=mod2.predict(x_test)
ans3=mod3.predict(x_test)
ans4=mod4.predict(x_test)

# ans1=np.argmax(ans1,axis=1)
# ans2=np.argmax(ans2,axis=1)
# ans3=np.argmax(ans3,axis=1)
# ans4=np.argmax(ans4,axis=1)

print(" conv 2d ")
a=np.argmax(ans1,axis=1)
print(f1_score(y_test,a,average="weighted")*100)

print(" resnet ")
b=np.argmax(ans2,axis=1)
print(f1_score(y_test,b,average="weighted")*100)

print(" efficient net ")
c=np.argmax(ans3,axis=1)
print(f1_score(y_test,c,average="weighted")*100)

print(" mobile net ")
d=np.argmax(ans4,axis=1)
print(f1_score(y_test,d,average="weighted")*100)


first=(0.05*ans1)+(0.40*ans2)+(0.40*ans3)+(0.15*ans4)
firsty=np.argmax(first,axis=1)

second=(ans1+ans2+ans3+ans4)/4
secondy=np.argmax(second,axis=1)

third=(ans2+ans3+ans4)/3
thirdy=np.argmax(third,axis=1)

print(" soft voting f1 ")
print(f1_score(y_test,firsty,average="weighted")*100)

print(" equal voting f1 ")
print(f1_score(y_test,secondy,average="weighted")*100)

print(" top rated models f1 ")
print(f1_score(y_test,thirdy,average="weighted")*100)


import json
import os
import shutil

os.makedirs("/kaggle/working/saved_models", exist_ok=True)

model1.save("/kaggle/working/saved_models/custom_cnn.keras")
mod2.save("/kaggle/working/saved_models/resnet50.keras")
mod3.save("/kaggle/working/saved_models/efficientnet_b0.keras")
mod4.save("/kaggle/working/saved_models/mobilenet_v2.keras")

with open("/kaggle/working/saved_models/class_names.json", "w") as f:
  json.dump(lk, f)

shutil.make_archive(
    "/kaggle/working/saved_models_bundle", "zip", "/kaggle/working/saved_models"
)





# print(f1_score(y_test,ans1,average="weighted")*100)
# print(f1_score(y_test,ans2,average="weighted")*100)
# print(f1_score(y_test,ans3,average="weighted")*100)
# print(f1_score(y_test,ans4,average="weighted")*100)

# print(classification_report(y_test,ans1))
# print(classification_report(y_test,ans2))
# print(classification_report(y_test,ans3))
# print(classification_report(y_test,ans4))


