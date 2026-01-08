clear;
close all;

addpath(genpath('/data01/user-storage/zitong/matlab_third_toolbox'))

%% files
root_path = ['/data01/user-storage/zitong/data/ISIT_DaT/data/'];

mask = zeros(128,128,128);
mask(22:106,22:106,33:94) = 1;

for dataset = {'train','test'}
    fid = fopen([root_path, 'pat_id_',dataset{1},'.txt'], 'r');
    lines = textscan(fid, '%s', 'Delimiter', '\n');
    fclose(fid);
    pat_list = lines{1};

    for f_id = 1:length(pat_list)
    
        p_id = pat_list{f_id};

        f = fopen([root_path,dataset{1},'/',p_id,'/CT/CT.ict'],'r');
        ct = fread(f,'float32').*mask(:);
        fclose(f);
        ct = (ct-min(ct))/(max(ct)-min(ct))*100;
        ct = reshape(ct,128,128,128);

        writeNPY(ct,[root_path,dataset{1},'/',p_id,'/CT/CT.npy']);

    end
end