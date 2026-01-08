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

for p_id = 1:length(pat_list)
    pat_id = pat_list(p_id);
    pat_id = pat_id{1}

    f = fopen([root_path,'raw_data/',pat_id,'/tot_act_av.bin'],'r');
    act = fread(f,'float32');
    fclose(f);
    roi_act = unique(act);
    current_freesurfer_segm_img = load_nii(['./Reg_T1_to_CT_v2/',subjList{index_sub},'_freesurfer_roi.nii.gz']);


    mask = zeros(128,128,128,5);
    for i = 1:length(roi_act)
        if length(act) == 512*512*74
            cur_mask = zeros(128,128,128);
            cur_mask(22:106,22:106,34:95) = flip(flip(imresize3(reshape(int8(act==roi_act(i)),512,512,74),[85,85,62],'nearest'),2),3);
            mask(:,:,:,i) = cur_mask;
        elseif length(act) == 512*512*111
            cur_mask = zeros(128,128,128);
            cur_mask(22:106,22:106,34:95) = flip(flip(imresize3(reshape(int8(act==roi_act(i)),512,512,111),[85,85,62],'nearest'),2),3);
            mask(:,:,:,i) = cur_mask;
        else
            length(act)/512/512
        end
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i),'.bin'],'w');
        fwrite(f,cur_mask,'float32');
        fclose(f);
        
    end

    for i = 3:5
        cur_mask = mask(:,:,:,i);
        [VOI1,VOI2] = separate_VOIs(cur_mask);
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i),'_1.bin'],'w');
        fwrite(f,VOI1,'float32');
        fclose(f);
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(i),'_2.bin'],'w');
        fwrite(f,VOI2,'float32');
        fclose(f);
    end

    save([root_path,'test/',pat_id,'/roi_mask.mat'],'mask');
    save([root_path,'test/',pat_id,'/gt_roi_act.mat'],'roi_act');

    
end