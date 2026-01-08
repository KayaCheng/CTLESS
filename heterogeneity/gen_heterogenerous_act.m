clear;
close all;
addpath(genpath('/data01/user-storage/zitong/matlab_third_toolbox'))
addpath('/data01/user-storage/zitong/data/brain_txless/NIFTI_yasheng')
% parpool(12, 'IdleTimeout', Inf)
%%

CT_res = 128;

root_path = '/data01/user-storage/zitong/data/ISIT_DaT/data/';

fid = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/pat_id_PD.txt'], 'r');
lines = textscan(fid, '%s', 'Delimiter', '\n');
fclose(fid);
pat_list = lines{1};

for p_id = 1:length(pat_list)
    pat_id = pat_list(p_id);
    pat_id = pat_id{1}

    f = fopen([root_path,'raw_data/',pat_id,'/tot_act_av.bin'],'r');
    act_ori = fread(f,'float32');
    fclose(f);

    act_het = act_ori;

    X_size = 512;
    Y_size = 512;
    Z_size = size(act_het,1)/X_size/Y_size;
    act_unique = unique(act_het);
    act_het = reshape(act_het,X_size,Y_size,Z_size);
    
    for l = [3,4,5]
        cur_mask = (act_het==act_unique(l));
        loc = findValueIndices(cur_mask,1);
        p = 400;
        cur_f_h = lumpy_model(X_size,Y_size,Z_size, p, loc, 0.35/0.35*2);
        cur_f_h(cur_mask==0) = 0;
        cur_f_h = cur_f_h / mean(nonzeros(cur_f_h)) * mean(nonzeros(act_ori(:).*cur_mask(:)));
        act_het(cur_mask) = cur_f_h(cur_mask);
    end

    for w = [0,0.2,0.4,0.6,0.8,1]
        act = w*act_het(:)+(1-w)*act_ori(:);
        f = fopen([root_path,'raw_data/',pat_id,'/tot_act_av_het_w',num2str(w*10),'.bin'],'w');
        fwrite(f,act,'float32');
        fclose(f);
    end
end