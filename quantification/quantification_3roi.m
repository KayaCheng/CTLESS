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

gt_act = zeros(length(pat_list),7);
ctac_act_ge = zeros(length(pat_list),7);
ctac_act_sms = zeros(length(pat_list),7);
uac_act_ge = zeros(length(pat_list),7);
uac_act_sms = zeros(length(pat_list),7);

ctless_act_ge_sms = zeros(length(pat_list),7);
ctless_act_ge_ge = zeros(length(pat_list),7);
ctless_act_sms_sms = zeros(length(pat_list),7);
ctless_act_sms_ge = zeros(length(pat_list),7);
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

    prj_scale_factor = sum(prj_smd)/1.5; % in 1e6
    smd_scale_factor = 1e6/sum(act);

    prj_scale_factor_v2 = sum(prj_smd)/1.5e6;
    smd_scale_factor_v2 = sum(act)/1e6;

    scale_factor = 1e3 * rec_pixel_size^3 * prj_scale_factor * smd_scale_factor * prj_pixel_size;
    scale_factor_v2 = 1e3 * prj_scale_factor_v2 * smd_scale_factor_v2;

    load([root_path,'test/',pat_id,'/gt_roi_act.mat']);
    gt_act(p_id,1) = roi_act(2);
    gt_act(p_id,2:3) = roi_act(3);
    gt_act(p_id,4:5) = roi_act(4);
    gt_act(p_id,6:7) = roi_act(5);

    %% CTAC-GE
    f = fopen([root_path,'test/',pat_id,'/CTAC_rec/GE_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            ctac_act_ge(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctac_act_ge(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctac_act_ge(p_id,i) = cur_mean;
            end
        end
    end

    %% CTAC-SMS
    f = fopen([root_path,'test/',pat_id,'/CTAC_rec/SMS_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            ctac_act_sms(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctac_act_sms(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctac_act_sms(p_id,i) = cur_mean;
            end
        end
    end

    %% UAC-GE
    f = fopen([root_path,'test/',pat_id,'/UAC_rec/GE_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            uac_act_ge(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                uac_act_ge(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                uac_act_ge(p_id,i) = cur_mean;
            end
        end
    end

    %% UAC-SMS
    f = fopen([root_path,'test/',pat_id,'/UAC_rec/SMS_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            uac_act_sms(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                uac_act_sms(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                uac_act_sms(p_id,i) = cur_mean;
            end
        end
    end

    %% CTLESS
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_GEmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            ctless_act_ge_ge(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctless_act_ge_ge(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctless_act_ge_ge(p_id,i) = cur_mean;
            end
        end
    end
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_SMSmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            ctless_act_ge_sms(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctless_act_ge_sms(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctless_act_ge_sms(p_id,i) = cur_mean;
            end
        end
    end
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_SMSmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            ctless_act_sms_sms(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctless_act_sms_sms(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctless_act_sms_sms(p_id,i) = cur_mean;
            end
        end
    end
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_GEmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            ctless_act_sms_ge(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctless_act_sms_ge(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                ctless_act_sms_ge(p_id,i) = cur_mean;
            end
        end
    end

end

save('ctac_ge_v2.mat','ctac_act_ge');
save('ctac_sms_v2.mat','ctac_act_sms');
save('uac_ge_v2.mat','uac_act_ge');
save('uac_sms_v2.mat','uac_act_sms');
save('gt_ge_v2.mat','gt_act');
save('ctless_ge_ge_v2.mat','ctless_act_ge_ge');
save('ctless_ge_sms_v2.mat','ctless_act_ge_sms');
save('ctless_sms_sms_v2.mat','ctless_act_sms_sms');
save('ctless_sms_ge_v2.mat','ctless_act_sms_ge');
