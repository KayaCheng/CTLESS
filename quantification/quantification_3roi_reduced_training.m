clear;
addpath(genpath('/data01/user-storage/zitong/matlab_third_toolbox'))
% parpool(12, 'IdleTimeout', Inf)
%%

num_train = 174;

CT_res = 128;

root_path = '/data01/user-storage/zitong/data/ISIT_DaT/data/';

fid = fopen([root_path,'pat_id_test.txt'], 'r');
lines = textscan(fid, '%s', 'Delimiter', '\n');
fclose(fid);
pat_list = lines{1};

ctless_ge_sms_act = zeros(length(pat_list),7);
ctless_ge_ge_act = zeros(length(pat_list),7);
ctless_sms_sms_act = zeros(length(pat_list),7);
ctless_sms_ge_act = zeros(length(pat_list),7);

estDL_ge_sms_act = zeros(length(pat_list),7);
estDL_ge_ge_act = zeros(length(pat_list),7);
estDL_sms_sms_act = zeros(length(pat_list),7);
estDL_sms_ge_act = zeros(length(pat_list),7);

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

    % %% CTLESS
    % f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_seg_',num2str(num_train),'_GEmodel_it10.img'],'r');
    % rec = fread(f,'float32');
    % fclose(f);
    % rec_scaled = rec*scale_factor;
    % for i = 1:7
    %     if i == 1
    %         f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
    %         cur_mask = fread(f,'float32');
    %         fclose(f);
    %         cur_mean = mean(rec_scaled(cur_mask == 1));
    %         ctless_ge_ge_act(p_id,i) = cur_mean;
    %     else
    %         if mod(i,2) == 0 
    %             f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
    %             cur_mask = fread(f,'float32');
    %             fclose(f);
    %             cur_mean = mean(rec_scaled(cur_mask == 1));
    %             ctless_ge_ge_act(p_id,i) = cur_mean;
    %         else
    %             f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
    %             cur_mask = fread(f,'float32');
    %             fclose(f);
    %             cur_mean = mean(rec_scaled(cur_mask == 1));
    %             ctless_ge_ge_act(p_id,i) = cur_mean;
    %         end
    %     end
    % end
    % f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_seg_',num2str(num_train),'_SMSmodel_it10.img'],'r');
    % rec = fread(f,'float32');
    % fclose(f);
    % rec_scaled = rec*scale_factor;
    % for i = 1:7
    %     if i == 1
    %         f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
    %         cur_mask = fread(f,'float32');
    %         fclose(f);
    %         cur_mean = mean(rec_scaled(cur_mask == 1));
    %         ctless_ge_sms_act(p_id,i) = cur_mean;
    %     else
    %         if mod(i,2) == 0 
    %             f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
    %             cur_mask = fread(f,'float32');
    %             fclose(f);
    %             cur_mean = mean(rec_scaled(cur_mask == 1));
    %             ctless_ge_sms_act(p_id,i) = cur_mean;
    %         else
    %             f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
    %             cur_mask = fread(f,'float32');
    %             fclose(f);
    %             cur_mean = mean(rec_scaled(cur_mask == 1));
    %             ctless_ge_sms_act(p_id,i) = cur_mean;
    %         end
    %     end
    % end
    % f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_seg_',num2str(num_train),'_SMSmodel_it10.img'],'r');
    % rec = fread(f,'float32');
    % fclose(f);
    % rec_scaled = rec*scale_factor;
    % for i = 1:7
    %     if i == 1
    %         f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
    %         cur_mask = fread(f,'float32');
    %         fclose(f);
    %         cur_mean = mean(rec_scaled(cur_mask == 1));
    %         ctless_sms_sms_act(p_id,i) = cur_mean;
    %     else
    %         if mod(i,2) == 0 
    %             f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
    %             cur_mask = fread(f,'float32');
    %             fclose(f);
    %             cur_mean = mean(rec_scaled(cur_mask == 1));
    %             ctless_sms_sms_act(p_id,i) = cur_mean;
    %         else
    %             f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
    %             cur_mask = fread(f,'float32');
    %             fclose(f);
    %             cur_mean = mean(rec_scaled(cur_mask == 1));
    %             ctless_sms_sms_act(p_id,i) = cur_mean;
    %         end
    %     end
    % end
    % f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_seg_',num2str(num_train),'_GEmodel_it10.img'],'r');
    % rec = fread(f,'float32');
    % fclose(f);
    % rec_scaled = rec*scale_factor;
    % for i = 1:7
    %     if i == 1
    %         f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
    %         cur_mask = fread(f,'float32');
    %         fclose(f);
    %         cur_mean = mean(rec_scaled(cur_mask == 1));
    %         ctless_sms_ge_act(p_id,i) = cur_mean;
    %     else
    %         if mod(i,2) == 0 
    %             f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
    %             cur_mask = fread(f,'float32');
    %             fclose(f);
    %             cur_mean = mean(rec_scaled(cur_mask == 1));
    %             ctless_sms_ge_act(p_id,i) = cur_mean;
    %         else
    %             f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
    %             cur_mask = fread(f,'float32');
    %             fclose(f);
    %             cur_mean = mean(rec_scaled(cur_mask == 1));
    %             ctless_sms_ge_act(p_id,i) = cur_mean;
    %         end
    %     end
    % end

    %% estDL
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_est_',num2str(num_train),'_GEmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            estDL_ge_ge_act(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                estDL_ge_ge_act(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                estDL_ge_ge_act(p_id,i) = cur_mean;
            end
        end
    end
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/GE_est_',num2str(num_train),'_SMSmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            estDL_ge_sms_act(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                estDL_ge_sms_act(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                estDL_ge_sms_act(p_id,i) = cur_mean;
            end
        end
    end
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_est_',num2str(num_train),'_SMSmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            estDL_sms_sms_act(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                estDL_sms_sms_act(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                estDL_sms_sms_act(p_id,i) = cur_mean;
            end
        end
    end
    f = fopen([root_path,'test/',pat_id,'/CTLESS_rec/SMS_est_',num2str(num_train),'_GEmodel_it10.img'],'r');
    rec = fread(f,'float32');
    fclose(f);
    rec_scaled = rec*scale_factor;
    for i = 1:7
        if i == 1
            f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i+1),'.bin'],'r');
            cur_mask = fread(f,'float32');
            fclose(f);
            cur_mean = mean(rec_scaled(cur_mask == 1));
            estDL_sms_ge_act(p_id,i) = cur_mean;
        else
            if mod(i,2) == 0 
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_1.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                estDL_sms_ge_act(p_id,i) = cur_mean;
            else
                f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(ceil((i-1)/2)+2),'_2.bin'],'r');
                cur_mask = fread(f,'float32');
                fclose(f);
                cur_mean = mean(rec_scaled(cur_mask == 1));
                estDL_sms_ge_act(p_id,i) = cur_mean;
            end
        end
    end

end

% save(['./reduced_training/',num2str(num_train),'/ctless_ge_ge_act.mat'],'ctless_ge_ge_act');
% save(['./reduced_training/',num2str(num_train),'/ctless_ge_sms_act.mat'],'ctless_ge_sms_act');
% save(['./reduced_training/',num2str(num_train),'/ctless_sms_sms_act.mat'],'ctless_sms_sms_act');
% save(['./reduced_training/',num2str(num_train),'/ctless_sms_ge_act.mat'],'ctless_sms_ge_act');

save(['./reduced_training/',num2str(num_train),'/estDL_ge_ge_act.mat'],'estDL_ge_ge_act');
save(['./reduced_training/',num2str(num_train),'/estDL_ge_sms_act.mat'],'estDL_ge_sms_act');
save(['./reduced_training/',num2str(num_train),'/estDL_sms_sms_act.mat'],'estDL_sms_sms_act');
save(['./reduced_training/',num2str(num_train),'/estDL_sms_ge_act.mat'],'estDL_sms_ge_act');
