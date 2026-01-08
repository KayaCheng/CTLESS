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

mask = zeros(128,128,128);
mask(22:106,22:106,33:94) = 1;

for train_num = [174,150,124,100,75,50]
    train_num
    for p_id = 1:length(pat_list)
        pat_id = pat_list(p_id);
        pat_id = pat_id{1};

        f = fopen([root_path,'test/',pat_id,'/CT/CT.ict'],'r');
        ct = fread(f,'float32').*mask(:);
        fclose(f);

        pred_sms_trained_ge_input = readNPY([root_path,'test/',pat_id,'/CT/CT_pred_est_',num2str(train_num),'_sms_trained_ge_input.npy']);
        ict_sms_trained_ge_input = pred_sms_trained_ge_input/100*(max(ct)-min(ct))+min(ct);

        pred_sms_trained_sms_input = readNPY([root_path,'test/',pat_id,'/CT/CT_pred_est_',num2str(train_num),'_sms_trained_sms_input.npy']);
        ict_sms_trained_sms_input = pred_sms_trained_sms_input/100*(max(ct)-min(ct))+min(ct);

        pred_ge_trained_ge_input = readNPY([root_path,'test/',pat_id,'/CT/CT_pred_est_',num2str(train_num),'_ge_trained_ge_input.npy']);
        ict_ge_trained_ge_input = pred_ge_trained_ge_input/100*(max(ct)-min(ct))+min(ct);

        pred_ge_trained_sms_input = readNPY([root_path,'test/',pat_id,'/CT/CT_pred_est_',num2str(train_num),'_ge_trained_sms_input.npy']);
        ict_ge_trained_sms_input = pred_ge_trained_sms_input/100*(max(ct)-min(ct))+min(ct);

        f = fopen([root_path,'test/',pat_id,'/CT/CT_est_',num2str(train_num),'_sms_trained_ge_input.ict'],'w');
        fwrite(f,ict_sms_trained_ge_input,'float32');
        fclose(f);
        f = fopen([root_path,'test/',pat_id,'/CT/CT_est_',num2str(train_num),'_sms_trained_sms_input.ict'],'w');
        fwrite(f,ict_sms_trained_sms_input,'float32');
        fclose(f);
        f = fopen([root_path,'test/',pat_id,'/CT/CT_est_',num2str(train_num),'_ge_trained_ge_input.ict'],'w');
        fwrite(f,ict_ge_trained_ge_input,'float32');
        fclose(f);
        f = fopen([root_path,'test/',pat_id,'/CT/CT_est_',num2str(train_num),'_ge_trained_sms_input.ict'],'w');
        fwrite(f,ict_ge_trained_sms_input,'float32');
        fclose(f);
    end
end