clear;
close all;
addpath(genpath('/data01/user-storage/zitong/matlab_third_toolbox'))
% parpool(12, 'IdleTimeout', Inf)
%%

CT_res = 128;

root_path = '/data01/user-storage/zitong/data/ISIT_DaT/data/';

fid = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/pat_id_test.txt'], 'r');
lines = textscan(fid, '%s', 'Delimiter', '\n');
fclose(fid);
pat_list = lines{1};

for train_num = [150,124,100,75,50]
    for p_id = 1:length(pat_list)
        pat_id = pat_list(p_id);
        pat_id = pat_id{1}

        pred_sms_trained_ge_input = readNPY([root_path,'test/',pat_id,'/CT/CT_pred_seg_',num2str(train_num),'_sms_trained_ge_input.npy']);
        [maxValue, ~] = max(pred_sms_trained_ge_input, [], 4);
        pred_sms_trained_ge_input = pred_sms_trained_ge_input == maxValue;
        pred_sms_trained_sms_input = readNPY([root_path,'test/',pat_id,'/CT/CT_pred_seg_',num2str(train_num),'_sms_trained_sms_input.npy']);
        [maxValue, ~] = max(pred_sms_trained_sms_input, [], 4);
        pred_sms_trained_sms_input = pred_sms_trained_sms_input == maxValue;
        pred_ge_trained_ge_input = readNPY([root_path,'test/',pat_id,'/CT/CT_pred_seg_',num2str(train_num),'_ge_trained_ge_input.npy']);
        [maxValue, ~] = max(pred_ge_trained_ge_input, [], 4);
        pred_ge_trained_ge_input = pred_ge_trained_ge_input == maxValue;
        pred_ge_trained_sms_input = readNPY([root_path,'test/',pat_id,'/CT/CT_pred_seg_',num2str(train_num),'_ge_trained_sms_input.npy']);
        [maxValue, ~] = max(pred_ge_trained_sms_input, [], 4);
        pred_ge_trained_sms_input = pred_ge_trained_sms_input == maxValue;

        mu = readNPY([root_path,'test/',pat_id,'/CT/mu.npy']);

        ict_sms_trained_ge_input = sum(pred_sms_trained_ge_input .* reshape(mu, [1, 1, 1, length(mu)]), 4);
        ict_sms_trained_sms_input = sum(pred_sms_trained_sms_input .* reshape(mu, [1, 1, 1, length(mu)]), 4);
        ict_ge_trained_ge_input = sum(pred_ge_trained_ge_input .* reshape(mu, [1, 1, 1, length(mu)]), 4);
        ict_ge_trained_sms_input = sum(pred_ge_trained_sms_input .* reshape(mu, [1, 1, 1, length(mu)]), 4);

        f = fopen([root_path,'test/',pat_id,'/CT/CT_seg_',num2str(train_num),'_sms_trained_ge_input.ict'],'w');
        fwrite(f,ict_sms_trained_ge_input,'float32');
        fclose(f);
        f = fopen([root_path,'test/',pat_id,'/CT/CT_seg_',num2str(train_num),'_sms_trained_sms_input.ict'],'w');
        fwrite(f,ict_sms_trained_sms_input,'float32');
        fclose(f);
        f = fopen([root_path,'test/',pat_id,'/CT/CT_seg_',num2str(train_num),'_ge_trained_ge_input.ict'],'w');
        fwrite(f,ict_ge_trained_ge_input,'float32');
        fclose(f);
        f = fopen([root_path,'test/',pat_id,'/CT/CT_seg_',num2str(train_num),'_ge_trained_sms_input.ict'],'w');
        fwrite(f,ict_ge_trained_sms_input,'float32');
        fclose(f);
    end
end