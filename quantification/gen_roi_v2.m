clear;
close all;
addpath(genpath('/data01/user-storage/zitong/matlab_third_toolbox'))
addpath('/data01/user-storage/zitong/data/brain_txless/NIFTI_yasheng')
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

    current_freesurfer_segm_img = load_nii(['/data01/user-storage/zitong/data/brain_txless/Reg_T1_to_CT_v2/',pat_id,'_freesurfer_roi.nii.gz']);
    current_freesurfer_segm_img = current_freesurfer_segm_img.img;

    mask = zeros(128,128,128,7);
    roi_act = zeros(7,1);
    i = 2;
    for voi_ind = [11,50,12,51,13,52]
        cur_voi = zeros(size(current_freesurfer_segm_img));
        cur_voi(findND(current_freesurfer_segm_img == voi_ind)) = 1;
        cur_mask = zeros(128,128,128);
        cur_mask(22:106,22:106,34:95) = flip(flip(imresize3(cur_voi,[85,85,62],'nearest'),2),3);
        mask(:,:,:,i) = cur_mask;
        f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(voi_ind),'.bin'],'w');
        fwrite(f,cur_mask,'float32');
        fclose(f);
        roi_act(i) = mean(act(findND(current_freesurfer_segm_img == voi_ind)));
        i = i + 1;
    end

    cur_voi = zeros(size(current_freesurfer_segm_img));
    for regions = [2 7 8 16 17 18 26 28 77 41 46 47 53 54 58 60 251:1:255 1001:1:1035 2001:1:2035 3001:1:3035 4001:1:4035 5001 5002]
        cur_voi(findND(current_freesurfer_segm_img == regions)) = 1;
    end
    cur_mask = zeros(128,128,128);
    cur_mask(22:106,22:106,34:95) = flip(flip(imresize3(cur_voi,[85,85,62],'nearest'),2),3);
    mask(:,:,:,1) = cur_mask;
    f = fopen([root_path,'test/',pat_id,'/roi_mask_',num2str(0),'.bin'],'w');
    fwrite(f,cur_mask,'float32');
    fclose(f);
    roi_act(1) = 100;
    
    save([root_path,'test/',pat_id,'/roi_mask_v2.mat'],'mask');
    save([root_path,'test/',pat_id,'/gt_roi_act_v2.mat'],'roi_act');

    
end