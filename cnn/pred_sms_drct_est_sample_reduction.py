##############################################################################
# Import Libraries
##############################################################################
import numpy as np
import scipy.io as sio
import os
import sys

from keras.utils import to_categorical
import tensorflow as tf
from keras import backend as K
K.set_image_data_format('channels_last')

from keras.models import load_model

##############################################################################
# Load model
##############################################################################
# weight_name = '/unet_ag_multidecoder_dualwindow_moveTopEmpty_startfilter_32_filtersize_3_stride_2_dropout_0dot1_bn_0_batchsize4_seperate_dice_output_resolution128_epoches350_half_train_forSPIE_final/'

train_num = sys.argv[1]

weight_name = f'/sms_unet_drct_est_startfilter_16_filtersize_3_stride_2_dropout_0dot1_bn_0_batchsize4_output_resolution128_epoches300_samples{train_num}/'

epoch_ind = {'174':290,'150':280,'124':280,'100':290,'75':260,'50':280}

model_n = '/data01/user-storage/zitong/data/ISIT_DaT/src/cnn/history' \
            + weight_name + '/' \
            + 'ep'+str(epoch_ind[train_num])+'.hdf5'

model = load_model(model_n,compile=False)

pred_model = model.layers[-2]

output_folder = 'DRCT_est_rec'

##############################################################################
# Load test data 1
##############################################################################

output_name = f'drct_est_{train_num}_sms_trained_sms_input'
data_folder = '/data01/user-storage/zitong/data/ISIT_DaT/data/'
num_test = 46

output_res = 128

sample_names = os.listdir(f'{data_folder}/test/')
sample_names.sort()

X_test = np.zeros((num_test,128,128,128,1))
Y_test = np.empty((num_test),dtype=object)

# load valing files
j = 0
for ind_test in sample_names:

    if not os.path.exists(f'{data_folder}test/{ind_test}/{output_folder}/'):
        os.makedirs(f'{data_folder}test/{ind_test}/{output_folder}/')

    Y_test[j] = f'{data_folder}test/{ind_test}/{output_folder}/{output_name}.npy'
    sample = np.load(f'{data_folder}/test/{ind_test}/pri_rec/pri_drct_sms.npy')
    X_test[j,:,:,:,0] = sample*100
    j = j + 1
    print(f'{round(j/num_test*100,2)}%', end='\r')

print("-------------------Val sample size---------------------")
print(X_test.shape)
print("--------------------Val label size---------------------")
print(Y_test.shape)

##############################################################################
# predict 1
##############################################################################

for i in range(num_test):
       
    print('Progress: '+str(round(i/num_test*100,2))+'%', end='\r')

    sample = X_test[i]

    # Make prediction and save 
    pred = pred_model.predict(np.reshape(sample,[1,output_res,output_res,output_res,1]))
    pred = np.squeeze(pred)/100
    try:
        np.save(Y_test[i],pred)
    except:
        print(Y_test[i])


##############################################################################
# Load test data 2
##############################################################################

output_name = f'drct_est_{train_num}_sms_trained_ge_input'
data_folder = '/data01/user-storage/zitong/data/ISIT_DaT/data/'
num_test = 46

output_res = 128

sample_names = os.listdir(f'{data_folder}/test/')
sample_names.sort()

X_test = np.zeros((num_test,128,128,128,1))
Y_test = np.empty((num_test),dtype=object)

# load valing files
j = 0
for ind_test in sample_names:
    Y_test[j] = f'{data_folder}test/{ind_test}/{output_folder}/{output_name}.npy'
    sample = np.load(f'{data_folder}/test/{ind_test}/pri_rec/pri_drct_ge.npy')
    X_test[j,:,:,:,0] = sample*100
    j = j + 1
    print(f'{round(j/num_test*100,2)}%', end='\r')

print("-------------------Val sample size---------------------")
print(X_test.shape)
print("--------------------Val label size---------------------")
print(Y_test.shape)

##############################################################################
# predict 2
##############################################################################

for i in range(num_test):
       
    print('Progress: '+str(round(i/num_test*100,2))+'%', end='\r')

    sample = X_test[i]

    # Make prediction and save 
    pred = pred_model.predict(np.reshape(sample,[1,output_res,output_res,output_res,1]))
    pred = np.squeeze(pred)/100
    try:
        np.save(Y_test[i],pred)
    except:
        print(Y_test[i])