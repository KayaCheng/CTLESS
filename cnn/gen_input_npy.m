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
    
        p_id = pat_list{f_id}

        f = fopen([root_path,dataset{1},'/',p_id,'/pri_rec/GE_it10.img'],'r');
        pri_ge = fread(f,'float32').*mask(:);
        fclose(f);
        pri_ge = (pri_ge-min(pri_ge))/(max(pri_ge)-min(pri_ge))*100;
        pri_ge = reshape(pri_ge,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/sca_rec/GE_it10.img'],'r');
        sca_ge = fread(f,'float32').*mask(:);
        fclose(f);
        sca_ge = (sca_ge-min(sca_ge))/(max(sca_ge)-min(sca_ge))*100;
        sca_ge = reshape(sca_ge,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/CTAC_rec/GE_it10.img'],'r');
        ctac_ge = fread(f,'float32').*mask(:);
        fclose(f);
        ctac_ge = reshape(ctac_ge,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/pri_rec/GE_it10.img'],'r');
        pri_drct_ge = fread(f,'float32').*mask(:);
        fclose(f);
        pri_drct_ge = reshape(pri_drct_ge,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/sca_rec/GE_it10.img'],'r');
        sca_drct_ge = fread(f,'float32').*mask(:);
        fclose(f);
        sca_drct_ge = reshape(sca_drct_ge,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/pri_rec/SMS_it10.img'],'r');
        pri_sms = fread(f,'float32').*mask(:);
        fclose(f);
        pri_sms = (pri_sms-min(pri_sms))/(max(pri_sms)-min(pri_sms))*100;
        pri_sms = reshape(pri_sms,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/sca_rec/SMS_it10.img'],'r');
        sca_sms = fread(f,'float32').*mask(:);
        fclose(f);
        sca_sms = (sca_sms-min(sca_sms))/(max(sca_sms)-min(sca_sms))*100;
        sca_sms = reshape(sca_sms,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/CTAC_rec/SMS_it10.img'],'r');
        ctac_sms = fread(f,'float32').*mask(:);
        fclose(f);
        ctac_sms = reshape(ctac_sms,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/pri_rec/SMS_it10.img'],'r');
        pri_drct_sms = fread(f,'float32').*mask(:);
        fclose(f);
        pri_drct_sms = reshape(pri_drct_sms,128,128,128);

        f = fopen([root_path,dataset{1},'/',p_id,'/sca_rec/SMS_it10.img'],'r');
        sca_drct_sms = fread(f,'float32').*mask(:);
        fclose(f);
        sca_drct_sms = reshape(sca_drct_sms,128,128,128);

        writeNPY(pri_ge,[root_path,dataset{1},'/',p_id,'/pri_rec/pri_ge.npy']);
        writeNPY(sca_ge,[root_path,dataset{1},'/',p_id,'/sca_rec/sca_ge.npy']);
        writeNPY(pri_drct_ge,[root_path,dataset{1},'/',p_id,'/pri_rec/pri_drct_ge.npy']);
        writeNPY(sca_drct_ge,[root_path,dataset{1},'/',p_id,'/sca_rec/sca_drct_ge.npy']);
        writeNPY(ctac_ge,[root_path,dataset{1},'/',p_id,'/CTAC_rec/CTAC_ge.npy']);
        writeNPY(pri_sms,[root_path,dataset{1},'/',p_id,'/pri_rec/pri_sms.npy']);
        writeNPY(sca_sms,[root_path,dataset{1},'/',p_id,'/sca_rec/sca_sms.npy']);
        writeNPY(pri_drct_sms,[root_path,dataset{1},'/',p_id,'/pri_rec/pri_drct_sms.npy']);
        writeNPY(sca_drct_sms,[root_path,dataset{1},'/',p_id,'/sca_rec/sca_drct_sms.npy']);
        writeNPY(ctac_sms,[root_path,dataset{1},'/',p_id,'/CTAC_rec/CTAC_sms.npy']);

    end
end