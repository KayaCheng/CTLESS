clear;

fid = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/pat_id_retest_PD.txt'], 'r');
lines = textscan(fid, '%s', 'Delimiter', '\n');
fclose(fid);

pat_list = lines{1};

k = 1;
for f_id = 1:length(pat_list)
    
    p_id = pat_list{f_id}

    if contains(p_id,'_')
        dose_level = 1.85e6
    else
        dose_level = 1.5e6
    end

    f = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/raw_data/',p_id,'/ge_670_tot_w1.a00'],'r');
    ge_pri = fread(f,'float32');
    fclose(f);
    f = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/raw_data/',p_id,'/ge_670_tot_w4.a00'],'r');
    ge_sca = fread(f,'float32');
    fclose(f);
    scale_factor = dose_level/sum(ge_pri);
    ge_pri = ge_pri*scale_factor;
    ge_sca = ge_sca*scale_factor;
    ge_pri = poissrnd(ge_pri);
    ge_sca = poissrnd(ge_sca);
    f = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/raw_data/',p_id,'/ge_670_tot_pri.a00'],'w');
    fwrite(f,ge_pri,'float32');
    fclose(f);
    f = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/raw_data/',p_id,'/ge_670_tot_sca.a00'],'w');
    fwrite(f,ge_sca,'float32');
    fclose(f);

    f = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/raw_data/',p_id,'/sms_tot_w1.a00'],'r');
    sms_pri = fread(f,'float32');
    fclose(f);
    f = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/raw_data/',p_id,'/sms_tot_w4.a00'],'r');
    sms_sca = fread(f,'float32');
    fclose(f);
    scale_factor = dose_level/sum(sms_pri);
    sms_pri = sms_pri*scale_factor;
    sms_sca = sms_sca*scale_factor;
    sms_pri = poissrnd(sms_pri);
    sms_sca = poissrnd(sms_sca);
    f = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/raw_data/',p_id,'/sms_tot_pri.a00'],'w');
    fwrite(f,sms_pri,'float32');
    fclose(f);
    f = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/raw_data/',p_id,'/sms_tot_sca.a00'],'w');
    fwrite(f,sms_sca,'float32');
    fclose(f);


end