## Library
import os
import numpy as np
import scipy.io as sio
import sys

import tensorflow as tf
from keras import backend as K
K.tensorflow_backend._get_available_gpus()
K.set_image_data_format('channels_last')

from keras.optimizers import Adam
from keras.models import Model
from keras.layers import Input, Conv3D, Conv3DTranspose, Dropout, BatchNormalization, Add, UpSampling3D, Lambda, Multiply, Activation, Concatenate
from keras.layers.advanced_activations import LeakyReLU
# from keras.layers.Activation import sigmoid
from keras.initializers import Constant
from keras.utils import multi_gpu_model
from keras.callbacks import ModelCheckpoint, Callback
from keras.utils.vis_utils import plot_model

from keras.utils import to_categorical
num_GPUs = 2
config = tf.ConfigProto(device_count = {'GPU': num_GPUs})
config.gpu_options.allow_growth = True
sess = tf.Session(config=config)
K.tensorflow_backend.set_session(sess)
def execute(cmd):
	print(cmd)
	os.system(cmd)

## MODEL

start_filter_num = 16
filter_size = 3
stride_size = 2
dropout_ratio = 0.1
batchnormflag = 0
batch_size = 4
num_epoches = 300
num_reg = 4
output_res = 128

training_sample = sys.argv[1]

export_path = '/data01/user-storage/zitong/data/ISIT_DaT/src/cnn/history/ge_unet_drct_est_'\
                                                                        + 'startfilter_' + str(start_filter_num) \
                                                                        + '_filtersize_' + str(filter_size) \
                                                                        + '_stride_' + str(stride_size) \
                                                                        + '_dropout_0dot' + str(int(10*dropout_ratio)) \
                                                                        + '_bn_' + str(batchnormflag) \
                                                                        + '_batchsize' + str(batch_size) \
                                                                        + '_output_resolution' + str(output_res) \
                                                                        + '_epoches' + str(num_epoches) \
                                                                        + '_samples' + training_sample \
                                                                        + '_reluoutput'

def add_conv_layer(num_filter, filter_size, stride_size, input_layer, drop_prob, batchnorm_flag, bias_ct=0.03, leaky_alpha=0.01):
    layer = Conv3D(num_filter, (filter_size, filter_size, filter_size), # num. of filters and kernel size 
                   strides=stride_size,
                   padding='same',
                   use_bias=True,
                   kernel_initializer='glorot_normal', # Xavier init
                   bias_initializer=Constant(value=bias_ct))(input_layer)
    if batchnorm_flag == 1:
        layer = BatchNormalization(axis=-1)(layer)  
    layer = LeakyReLU(alpha=leaky_alpha)(layer) # activation func. 
    layer = Dropout(drop_prob)(layer) 
    return layer

def add_transposed_conv_layer(num_filter, filter_size, stride_size, input_layer, drop_prob, batchnorm_flag, bias_ct=0.03, leaky_alpha=0.01):
    layer = Conv3DTranspose(num_filter, (filter_size, filter_size, filter_size), # num. of filters and kernel size 
                   strides=stride_size,
                   padding='same',
                   use_bias=True,
                   kernel_initializer='glorot_normal', # Xavier init
                   bias_initializer=Constant(value=bias_ct))(input_layer)
    if batchnorm_flag == 1:
        layer = BatchNormalization(axis=-1)(layer)  
    layer = LeakyReLU(alpha=leaky_alpha)(layer) # activation func. 
    layer = Dropout(drop_prob)(layer)
    return layer

def expend_as(tensor, rep):
    # Anonymous lambda function to expand the specified axis by a factor of argument, rep.
    # If tensor has shape (512,512,N), lambda will return a tensor of shape (512,512,N*rep), if specified axis=2
    my_repeat = Lambda(lambda x, repnum: K.repeat_elements(x, repnum, axis=4),
                       arguments={'repnum': rep})(tensor)
    return my_repeat

def AttnGatingBlock(x, g, inter_shape, leaky_alpha=0.01, batchnormflag=1):
    shape_x = K.int_shape(x)
    shape_g = K.int_shape(g)
    # Getting the gating signal to the same number of filters as the inter_shape
    phi_g = Conv3D(filters=inter_shape,
                   kernel_size=1,
                   strides=1,
                   padding='same')(g)
    # Getting the x signal to the same shape as the gating signal
    theta_x = Conv3D(filters=inter_shape,
                     kernel_size=3,
                     strides=(shape_x[1] // shape_g[1],
                              shape_x[2] // shape_g[2],
                              shape_x[3] // shape_g[3]),
                     padding='same')(x)
    # Element-wise addition of the gating and x signals
    add_xg = Add()([phi_g, theta_x])
    add_xg = LeakyReLU(alpha=leaky_alpha)(add_xg)
    # 1x1x1 convolution
    psi = Conv3D(filters=1, kernel_size=1, padding='same')(add_xg)
    psi = Activation(tf.nn.sigmoid)(psi)
    shape_sigmoid = K.int_shape(psi)
    # Upsampling psi back to the original dimensions of x signal
    upsample_sigmoid_xg = UpSampling3D(
        size=(shape_x[1] // shape_sigmoid[1], shape_x[2] // shape_sigmoid[2],
              shape_x[3] // shape_sigmoid[3]))(psi)
    # Expanding the filter axis to the number of filters in the original x signal
    upsample_sigmoid_xg = expend_as(upsample_sigmoid_xg, shape_x[4])
    # Element-wise multiplication of attention coefficients back onto original x signal
    attn_coefficients = Multiply()([upsample_sigmoid_xg, x])
    # Final 1x1x1 convolution to consolidate attention signal to original x dimensions
    output = Conv3D(filters=shape_x[4],
                    kernel_size=1,
                    strides=1,
                    padding='same')(attn_coefficients)
    return output

def decoder(start_filter_num, filter_size, stride_size, dropout_ratio, batchnormflag,conv1, conv2, conv3, conv4):
    # Decoder
    ag1 = AttnGatingBlock(conv3,conv4,start_filter_num*8,batchnormflag)
    up5 = add_transposed_conv_layer(start_filter_num*4, filter_size, (stride_size, stride_size, stride_size), conv4, dropout_ratio, batchnormflag)
    up5 = Add()([up5, ag1])
    conv5 = add_conv_layer(start_filter_num*4, filter_size, (1, 1, 1), up5, dropout_ratio, batchnormflag)
    
    ag2 = AttnGatingBlock(conv2,conv5,start_filter_num*4,batchnormflag)
    up6 = add_transposed_conv_layer(start_filter_num*2, filter_size, (stride_size, stride_size, stride_size), conv5, dropout_ratio, batchnormflag)
    up6 = Add()([up6, ag2])
    conv6 = add_conv_layer(start_filter_num*2, filter_size, (1, 1, 1), up6, dropout_ratio, batchnormflag)

    ag3 = AttnGatingBlock(conv1,conv6,start_filter_num*2,batchnormflag)
    up7 = add_transposed_conv_layer(start_filter_num, filter_size, (stride_size, stride_size, stride_size), conv6, dropout_ratio, batchnormflag)
    up7 = Add()([up7, ag3])
    conv7 = add_conv_layer(start_filter_num, filter_size, (1, 1, 1), up7, dropout_ratio, batchnormflag)
    
    # up7 = add_transposed_conv_layer(start_filter_num, filter_size, (stride_size, stride_size, 1), conv7, dropout_ratio, batchnormflag)
    # conv8 = add_conv_layer(start_filter_num, filter_size, (1, 1, 1), up7, dropout_ratio, batchnormflag)

    output = add_conv_layer(1, 1, (1, 1, 1), conv7, dropout_ratio, batchnormflag, leaky_alpha=0)
    return output

def nn_arch(start_filter_num, filter_size, stride_size, dropout_ratio, batchnormflag, input_size=(128,128,128,1)):
    input = Input(input_size) 
    # Encoder
    conv1 = add_conv_layer(start_filter_num, filter_size, (1, 1, 1), input, dropout_ratio, batchnormflag)
    down1 = add_conv_layer(start_filter_num*2, filter_size, (stride_size, stride_size, stride_size), conv1, dropout_ratio, batchnormflag)
    conv2 = add_conv_layer(start_filter_num*2, filter_size, (1, 1, 1), down1, dropout_ratio, batchnormflag)
    down2 = add_conv_layer(start_filter_num*4, filter_size, (stride_size, stride_size, stride_size), conv2, dropout_ratio, batchnormflag)
    conv3 = add_conv_layer(start_filter_num*4, filter_size, (1, 1, 1), down2, dropout_ratio, batchnormflag)
    down3 = add_conv_layer(start_filter_num*8, filter_size, (stride_size, stride_size, stride_size), conv3, dropout_ratio, batchnormflag)
    # bottleneck
    conv4 = add_conv_layer(start_filter_num*8, filter_size, (1, 1, 1), down3, dropout_ratio, batchnormflag)
    # Decoder
    output = decoder(start_filter_num,filter_size,stride_size,dropout_ratio,batchnormflag,conv1,conv2,conv3,conv4)
    model = Model(inputs=[input], outputs = [output])
    return model

model = nn_arch(start_filter_num, filter_size, stride_size, dropout_ratio, batchnormflag)
model.summary()
if os.path.isdir(export_path):
    val = input("Trying to create an export directory that already exists! Do you want to remove that directory? (Y/N):")
    if val == 'Y':
        execute('rm -r ' + export_path)
        execute('mkdir ' + export_path)
    else:
        raise Exception('Program ended.')
else:
	execute('mkdir ' + export_path)
plot_model(model, to_file=f'{export_path}/model_plot.png', show_shapes=True, show_layer_names=True)

## Load training data
data_folder = '/data01/user-storage/zitong/data/ISIT_DaT/data/'
num_train = int(training_sample)

sample_names = os.listdir(f'{data_folder}/train/')
sample_names.sort()
sample_names = sample_names[0:num_train]

X_train = np.zeros((num_train,128,128,128,1))
Y_train = np.zeros((num_train,output_res,output_res,128,1))

# load training files
j = 0
for ind_train in sample_names:
    cur_ct = np.load(f'{data_folder}/train/{ind_train}/CTAC_rec/CTAC_ge.npy')
    Y_train[j,:,:,:,0] = cur_ct*100
    
    # sample = np.load(f'{data_folder}/train/{ind_train}/sca_rec/sca_drct_ge.npy')
    # X_train[j,:,:,:,0] = sample*100

    sample = np.load(f'{data_folder}/train/{ind_train}/pri_rec/pri_drct_ge.npy')
    X_train[j,:,:,:,0] = sample*100
    
    j = j + 1
    print(f'{round(j/num_train*100,2)}%', end='\r')

print("-------------------Training sample size---------------------")
print(X_train.shape)
print("--------------------Training label size---------------------")
print(Y_train.shape)


data_folder = '/data01/user-storage/zitong/data/ISIT_DaT/data/'
num_val = 46

sample_names = os.listdir(f'{data_folder}/test/')
sample_names.sort()

X_val = np.zeros((num_val,128,128,128,1))
Y_val = np.zeros((num_val,output_res,output_res,128,1))

# load valing files
j = 0
for ind_val in sample_names:
    cur_ct = np.load(f'{data_folder}/train/{ind_train}/CTAC_rec/CTAC_ge.npy')
    Y_val[j,:,:,:,0] = cur_ct*100
    
    # sample = np.load(f'{data_folder}/test/{ind_val}/sca_rec/sca_drct_ge.npy')
    # X_val[j,:,:,:,0] = sample*100

    sample = np.load(f'{data_folder}/test/{ind_val}/pri_rec/pri_drct_ge.npy')
    X_val[j,:,:,:,0] = sample*100
    
    j = j + 1
    print(f'{round(j/num_val*100,2)}%', end='\r')

print("-------------------Val sample size---------------------")
print(X_val.shape)
print("--------------------Val label size---------------------")
print(Y_val.shape)

## Training
parallel_model = multi_gpu_model(model, num_GPUs)
opt = Adam(beta_1=0.85,beta_2=0.97)
parallel_model.compile(loss = 'mse', optimizer = opt)
# parallel_model.compile(loss = loss_fn, optimizer = 'adam', metrics = [dice_coef])

# region_idx = 5
# Y_train = np.concatenate((np.reshape(Y_train[:,:,:,:,region_idx],(num_train,output_res,output_res,32,1)), np.reshape(np.abs(Y_train[:,:,:,:,region_idx]-1),(num_train,output_res,output_res,32,1))), axis=-1)
# Y_val = np.concatenate((np.reshape(Y_val[:,:,:,:,region_idx],(num_val,output_res,output_res,32,1)), np.reshape(np.abs(Y_val[:,:,:,:,region_idx]-1),(num_val,output_res,output_res,32,1))), axis=-1)

# print("--------------------Val label size---------------------")
# print(Y_val.shape)

np.save(export_path+'/label.npy',Y_train[0])
np.save(export_path+'/sample.npy',X_train[0])

checkpoint = ModelCheckpoint(export_path + '/ep{epoch:03d}.hdf5', monitor='loss', verbose=1, save_best_only=False, mode='auto', period=10)

train_history = parallel_model.fit(x = X_train, y = Y_train, validation_data=(X_val, Y_val), batch_size = batch_size, epochs = num_epoches, verbose = 1, callbacks = [checkpoint], shuffle=True)

# Save
model.save(export_path + '/final.hdf5')

# plot the loss function progression during training
loss = train_history.history['loss']
val_loss = train_history.history['val_loss']

# Save datasets to a matfile to open later in matlab
mdict = {"train_loss": loss, "val_loss": val_loss}

# mdict = {"train_loss": loss, "val_loss": val_loss,
#          "train_acc":train_acc,"val_acc":val_acc
#          }

sio.savemat(export_path + '/stats.mat', mdict)
