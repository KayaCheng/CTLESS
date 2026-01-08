clear;
close all;
addpath(genpath('/data01/user-storage/zitong/matlab_third_toolbox'))
% parpool(12, 'IdleTimeout', Inf)
%%

CT_res = 128;
for dataset = {'train','test'}
    cur_dataset = dataset{1};
    root_path = '/data01/user-storage/zitong/data/ISIT_DaT/data/';

    fid = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/pat_id_',dataset{1},'.txt'], 'r');
    lines = textscan(fid, '%s', 'Delimiter', '\n');
    fclose(fid);
    pat_list = lines{1};

    for p_id = 1:length(pat_list)
        pat_id = pat_list(p_id);
        pat_id = pat_id{1}
        
        f = fopen([root_path,cur_dataset,'/',pat_id,'/CT/CT.ict']);
        CT = fread(f,'float32');
        fclose(f);
        CT = reshape(CT,CT_res,CT_res,128);

        seg = readNPY(['/data01/user-storage/zitong/data/brain_txless/attn_mask_512_v2/',pat_id,'_attn_mask_512.npy']);
        seg = imresize3(seg,[85 85 85],'nearest');
        seg = seg - 1;
        final_seg = ones(CT_res,CT_res,128)*2;
        final_seg(22:106, 23:107, 22:106) = seg;
        mu = [mean(CT(final_seg==0)),mean(CT(final_seg==1)),mean(CT(final_seg==2)),mean(CT(final_seg==3))];
        
        writeNPY(final_seg,[root_path,cur_dataset,'/',pat_id,'/CT/CT_mask.npy']);
        writeNPY(mu,[root_path,cur_dataset,'/',pat_id,'/CT/mu.npy']);
    end
end
