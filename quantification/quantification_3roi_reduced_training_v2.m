clear;
addpath(genpath('/data01/user-storage/zitong/matlab_third_toolbox'))
% parpool(12, 'IdleTimeout', Inf)
%%

num_train = 50;

CT_res = 128;

root_path = '/data01/user-storage/zitong/data/ISIT_DaT/data/';

fid = fopen([root_path,'pat_id_test.txt'], 'r');
lines = textscan(fid, '%s', 'Delimiter', '\n');
fclose(fid);
pat_list = lines{1};

ctless_act_ge_sms = zeros(length(pat_list),7);
ctless_act_ge_ge = zeros(length(pat_list),7);
ctless_act_sms_sms = zeros(length(pat_list),7);
ctless_act_sms_ge = zeros(length(pat_list),7);

estDL_act_ge_sms = zeros(length(pat_list),7);
estDL_act_ge_ge = zeros(length(pat_list),7);
estDL_act_sms_sms = zeros(length(pat_list),7);
estDL_act_sms_ge = zeros(length(pat_list),7);

% est_ctless_act = zeros(length(pat_list),8);

for p_id = 1:length(pat_list)
    pat_id = pat_list(p_id);
    pat_id = pat_id{1}

    
    f = fopen([root_path,'raw_data/',pat_id,'/ge_670_tot_w1.a00'],'r');
    prj_smd = fread(f,'float32');
    fclose(f);

    f = fopen([root_path,'raw_data/',pat_id,'/tot_act_av.bin'],'r');
    act = fread(f,'float32');
    fclose(f);

    rec_pixel_size = 0.35;
    prj_pixel_size = 0.35;
    act_pixel_size = 0.0586;

    if contains(pat_id,'_')
        prj_scale_factor = sum(prj_smd)/1.85; % in 1e6
    else
        prj_scale_factor = sum(prj_smd)/1.5; % in 1e6
    end

    % prj_scale_factor = sum(prj_smd)/1.5; % in 1e6
    smd_scale_factor = 1e6/sum(act);

    prj_scale_factor_v2 = sum(prj_smd)/1.5e6;
    smd_scale_factor_v2 = sum(act)/1e6;

    scale_factor = 1e3 * rec_pixel_size^3 * prj_scale_factor * smd_scale_factor * prj_pixel_size;
    scale_factor_v2 = 1e3 * prj_scale_factor_v2 * smd_scale_factor_v2;

    %% CTLESS
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_seg_',num2str(num_train),'_GEmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    voi_ind = [0,11,50,12,51,13,52];
    for i = 1:7
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind(i)),'.bin'],'r');
        cur_mask = fread(f,'float32');
        fclose(f);
        cur_mean = mean(rec_scaled(cur_mask == 1));
        ctless_act_ge_ge(p_id,i) = cur_mean;
    end

    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_seg_',num2str(num_train),'_SMSmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    voi_ind = [0,11,50,12,51,13,52];
    for i = 1:7
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind(i)),'.bin'],'r');
        cur_mask = fread(f,'float32');
        fclose(f);
        cur_mean = mean(rec_scaled(cur_mask == 1));
        ctless_act_ge_sms(p_id,i) = cur_mean;
    end

    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_seg_',num2str(num_train),'_SMSmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    voi_ind = [0,11,50,12,51,13,52];
    for i = 1:7
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind(i)),'.bin'],'r');
        cur_mask = fread(f,'float32');
        fclose(f);
        cur_mean = mean(rec_scaled(cur_mask == 1));
        ctless_act_sms_sms(p_id,i) = cur_mean;
    end

    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_seg_',num2str(num_train),'_GEmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    voi_ind = [0,11,50,12,51,13,52];
    for i = 1:7
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind(i)),'.bin'],'r');
        cur_mask = fread(f,'float32');
        fclose(f);
        cur_mean = mean(rec_scaled(cur_mask == 1));
        ctless_act_sms_ge(p_id,i) = cur_mean;
    end

    %% estDL
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_est_',num2str(num_train),'_GEmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    voi_ind = [0,11,50,12,51,13,52];
    for i = 1:7
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind(i)),'.bin'],'r');
        cur_mask = fread(f,'float32');
        fclose(f);
        cur_mean = mean(rec_scaled(cur_mask == 1));
        estDL_act_ge_ge(p_id,i) = cur_mean;
    end

    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_est_',num2str(num_train),'_SMSmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    voi_ind = [0,11,50,12,51,13,52];
    for i = 1:7
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind(i)),'.bin'],'r');
        cur_mask = fread(f,'float32');
        fclose(f);
        cur_mean = mean(rec_scaled(cur_mask == 1));
        estDL_act_ge_sms(p_id,i) = cur_mean;
    end
    
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_est_',num2str(num_train),'_SMSmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    voi_ind = [0,11,50,12,51,13,52];
    for i = 1:7
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind(i)),'.bin'],'r');
        cur_mask = fread(f,'float32');
        fclose(f);
        cur_mean = mean(rec_scaled(cur_mask == 1));
        estDL_act_sms_sms(p_id,i) = cur_mean;
    end

    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_est_',num2str(num_train),'_GEmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    voi_ind = [0,11,50,12,51,13,52];
    for i = 1:7
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind(i)),'.bin'],'r');
        cur_mask = fread(f,'float32');
        fclose(f);
        cur_mean = mean(rec_scaled(cur_mask == 1));
        estDL_act_sms_ge(p_id,i) = cur_mean;
    end

end

save(['./reduced_training/',num2str(num_train),'/ctless_ge_ge_v2.mat'],'ctless_act_ge_ge');
save(['./reduced_training/',num2str(num_train),'/ctless_ge_sms_v2.mat'],'ctless_act_ge_sms');
save(['./reduced_training/',num2str(num_train),'/ctless_sms_sms_v2.mat'],'ctless_act_sms_sms');
save(['./reduced_training/',num2str(num_train),'/ctless_sms_ge_v2.mat'],'ctless_act_sms_ge');

save(['./reduced_training/',num2str(num_train),'/estDL_ge_ge_v2.mat'],'estDL_act_ge_ge');
save(['./reduced_training/',num2str(num_train),'/estDL_ge_sms_v2.mat'],'estDL_act_ge_sms');
save(['./reduced_training/',num2str(num_train),'/estDL_sms_sms_v2.mat'],'estDL_act_sms_sms');
save(['./reduced_training/',num2str(num_train),'/estDL_sms_ge_v2.mat'],'estDL_act_sms_ge');
