clear;
addpath(genpath('/data01/user-storage/zitong/matlab_third_toolbox'))
% parpool(12, 'IdleTimeout', Inf)
%%

CT_res = 128;

root_path = '/data01/user-storage/zitong/data/ISIT_DaT/data/';

fid = fopen([root_path,'pat_id_test.txt'], 'r');
lines = textscan(fid, '%s', 'Delimiter', '\n');
fclose(fid);
pat_list = lines{1};

uac_ge_act_rmse = zeros(length(pat_list),1);
uac_sms_act_rmse = zeros(length(pat_list),1);

ctless_ge_sms_act_rmse = zeros(length(pat_list),1);
ctless_ge_ge_act_rmse = zeros(length(pat_list),1);
ctless_sms_sms_act_rmse = zeros(length(pat_list),1);
ctless_sms_ge_act_rmse = zeros(length(pat_list),1);

uac_ge_act_ssim = zeros(length(pat_list),1);
uac_sms_act_ssim = zeros(length(pat_list),1);

ctless_ge_sms_act_ssim = zeros(length(pat_list),1);
ctless_ge_ge_act_ssim = zeros(length(pat_list),1);
ctless_sms_sms_act_ssim = zeros(length(pat_list),1);
ctless_sms_ge_act_ssim = zeros(length(pat_list),1);

uac_ge_ct_rmse = zeros(length(pat_list),1);
uac_sms_ct_rmse = zeros(length(pat_list),1);

ctless_ge_sms_ct_rmse = zeros(length(pat_list),1);
ctless_ge_ge_ct_rmse = zeros(length(pat_list),1);
ctless_sms_sms_ct_rmse = zeros(length(pat_list),1);
ctless_sms_ge_ct_rmse = zeros(length(pat_list),1);

uac_ge_ct_ssim = zeros(length(pat_list),1);
uac_sms_ct_ssim = zeros(length(pat_list),1);

ctless_ge_sms_ct_ssim = zeros(length(pat_list),1);
ctless_ge_ge_ct_ssim = zeros(length(pat_list),1);
ctless_sms_sms_ct_ssim = zeros(length(pat_list),1);
ctless_sms_ge_ct_ssim = zeros(length(pat_list),1);

mask = zeros(128,128,128);
mask(22:106,22:106,33:94) = 1;

for p_id = 1:length(pat_list)
    pat_id = pat_list(p_id);
    pat_id = pat_id{1}

    %CT
    f = fopen([root_path,'test/',pat_id,'/CT/CT.ict'],'r');
    CT = fread(f,'float32');
    fclose(f);

    %% CTAC-GE
    f = fopen([root_path,'test/',pat_id,'/CTAC_rec/GE_it10.img'],'r');
    ctac_ge_rec = fread(f,'float32').*mask(:);
    fclose(f);

    %% CTAC-SMS
    f = fopen([root_path,'test/',pat_id,'/CTAC_rec/SMS_it10.img'],'r');
    ctac_sms_rec = fread(f,'float32').*mask(:);
    fclose(f);

    %% UAC-GE
    f = fopen([root_path,'test/',pat_id,'/UAC_rec/GE_it10.img'],'r');
    uac_ge_rec = fread(f,'float32').*mask(:);
    fclose(f);

    %% UAC-SMS
    f = fopen([root_path,'test/',pat_id,'/UAC_rec/SMS_it10.img'],'r');
    uac_sms_rec = fread(f,'float32').*mask(:);
    fclose(f);

    % UAC-GE CT
    f = fopen([root_path,'test/',pat_id,'/CT/CT_UAC_GE.ict'],'r');
    uac_ge_ct = fread(f,'float32').*mask(:);
    fclose(f);

    % UAC-SMS CT
    f = fopen([root_path,'test/',pat_id,'/CT/CT_UAC_SMS.ict'],'r');
    uac_sms_ct = fread(f,'float32').*mask(:);
    fclose(f);

    %% CTLESS
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_GEmodel_it10.img'],'r');
    ctless_ge_ge_rec = fread(f,'float32').*mask(:);
    fclose(f);
    f = fopen([root_path,'test/',pat_id,'/CT/CT_ge_trained_ge_input.ict'],'r');
    ctless_ge_ge_ct = fread(f,'float32').*mask(:);
    fclose(f);
    
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_SMSmodel_it10.img'],'r');
    ctless_ge_sms_rec = fread(f,'float32').*mask(:);
    fclose(f);
    f = fopen([root_path,'test/',pat_id,'/CT/CT_ge_trained_sms_input.ict'],'r');
    ctless_ge_sms_ct = fread(f,'float32').*mask(:);
    fclose(f);
    
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_SMSmodel_it10.img'],'r');
    ctless_sms_sms_rec = fread(f,'float32').*mask(:);
    fclose(f);
    f = fopen([root_path,'test/',pat_id,'/CT/CT_sms_trained_sms_input.ict'],'r');
    ctless_sms_sms_ct = fread(f,'float32').*mask(:);
    fclose(f);
    
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_GEmodel_it10.img'],'r');
    ctless_sms_ge_rec = fread(f,'float32').*mask(:);
    fclose(f);
    f = fopen([root_path,'test/',pat_id,'/CT/CT_sms_trained_ge_input.ict'],'r');
    ctless_sms_ge_ct = fread(f,'float32').*mask(:);
    fclose(f);
    
    % rec
    uac_ge_act_rmse(p_id) = (mse(uac_ge_rec,ctac_ge_rec)/mean(ctac_ge_rec)).^.5;
    uac_sms_act_rmse(p_id) = (mse(uac_sms_rec,ctac_sms_rec)/mean(ctac_sms_rec)).^.5;

    ctless_ge_sms_act_rmse(p_id) = (mse(ctless_ge_sms_rec,ctac_ge_rec)/mean(ctac_ge_rec)).^.5;
    ctless_ge_ge_act_rmse(p_id) = (mse(ctless_ge_ge_rec,ctac_ge_rec)/mean(ctac_ge_rec)).^.5;
    ctless_sms_sms_act_rmse(p_id) = (mse(ctless_ge_sms_rec,ctac_sms_rec)/mean(ctac_sms_rec)).^.5;
    ctless_sms_ge_act_rmse(p_id) = (mse(ctless_sms_ge_rec,ctac_sms_rec)/mean(ctac_sms_rec)).^.5;

    uac_ge_act_ssim(p_id) = ssim(uac_ge_rec,CT);
    uac_sms_act_ssim(p_id) = ssim(uac_sms_rec,CT);

    ctless_ge_sms_act_ssim(p_id) = ssim(ctless_ge_sms_ct,ctac_ge_rec);
    ctless_ge_ge_act_ssim(p_id) = ssim(ctless_ge_ge_ct,ctac_ge_rec);
    ctless_sms_sms_act_ssim(p_id) = ssim(ctless_sms_sms_ct,ctac_sms_rec);
    ctless_sms_ge_act_ssim(p_id) = ssim(ctless_sms_ge_ct,ctac_sms_rec);

    % ct
    uac_ge_ct_rmse(p_id) = (mse(uac_ge_ct,CT)/mean(CT)).^.5;
    uac_sms_ct_rmse(p_id) = (mse(uac_sms_ct,CT)/mean(CT)).^.5;

    ctless_ge_sms_ct_rmse(p_id) = (mse(ctless_ge_sms_ct,CT)/mean(CT)).^.5;
    ctless_ge_ge_ct_rmse(p_id) = (mse(ctless_ge_ge_ct,CT)/mean(CT)).^.5;
    ctless_sms_sms_ct_rmse(p_id) = (mse(ctless_ge_sms_ct,CT)/mean(CT)).^.5;
    ctless_sms_ge_ct_rmse(p_id) = (mse(ctless_sms_ge_ct,CT)/mean(CT)).^.5;

    uac_ge_ct_ssim(p_id) = ssim(uac_ge_ct,CT);
    uac_sms_ct_ssim(p_id) = ssim(uac_sms_ct,CT);

    ctless_ge_sms_ct_ssim(p_id) = ssim(ctless_ge_sms_ct,CT);
    ctless_ge_ge_ct_ssim(p_id) = ssim(ctless_ge_ge_ct,CT);
    ctless_sms_sms_ct_ssim(p_id) = ssim(ctless_sms_sms_ct,CT);
    ctless_sms_ge_ct_ssim(p_id) = ssim(ctless_sms_ge_ct,CT);
    
end

save('uac_ge_act_rmse.mat','uac_ge_act_rmse');
save('uac_sms_act_rmse.mat','uac_sms_act_rmse');
save('ctless_ge_sms_act_rmse.mat','ctless_ge_sms_act_rmse');
save('ctless_ge_ge_act_rmse.mat','ctless_ge_ge_act_rmse');
save('ctless_sms_sms_act_rmse.mat','ctless_sms_sms_act_rmse');
save('ctless_sms_ge_act_rmse.mat','ctless_sms_ge_act_rmse');
save('uac_ge_act_ssim.mat','uac_ge_act_ssim');
save('uac_sms_act_ssim.mat','uac_sms_act_ssim');
save('ctless_ge_sms_act_ssim.mat','ctless_ge_sms_act_ssim');
save('ctless_ge_ge_act_ssim.mat','ctless_ge_ge_act_ssim');
save('ctless_sms_sms_act_ssim.mat','ctless_sms_sms_act_ssim');
save('ctless_sms_ge_act_ssim.mat','ctless_sms_ge_act_ssim');

save('uac_ge_ct_rmse.mat','uac_ge_ct_rmse');
save('uac_sms_ct_rmse.mat','uac_sms_ct_rmse');
save('ctless_ge_sms_ct_rmse.mat','ctless_ge_sms_ct_rmse');
save('ctless_ge_ge_ct_rmse.mat','ctless_ge_ge_ct_rmse');
save('ctless_sms_sms_ct_rmse.mat','ctless_sms_sms_ct_rmse');
save('ctless_sms_ge_ct_rmse.mat','ctless_sms_ge_ct_rmse');
save('uac_ge_ct_ssim.mat','uac_ge_ct_ssim');
save('uac_sms_ct_ssim.mat','uac_sms_ct_ssim');
save('ctless_ge_sms_ct_ssim.mat','ctless_ge_sms_ct_ssim');
save('ctless_ge_ge_ct_ssim.mat','ctless_ge_ge_ct_ssim');
save('ctless_sms_sms_ct_ssim.mat','ctless_sms_sms_ct_ssim');
save('ctless_sms_ge_ct_ssim.mat','ctless_sms_ge_ct_ssim');