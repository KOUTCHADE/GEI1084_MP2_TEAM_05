function exporter_bin(nom, M)
% Écrit M en double, ordre colonnes, sans transposition.
  fid = fopen([nom '.bin'], 'w'); fwrite(fid, M, 'double'); fclose(fid);
  fid = fopen([nom '.hdr'], 'w');
  fprintf(fid, 'name=%s rows=%d cols=%d type=double order=column-major\n', nom, size(M,1), size(M,2));
  fclose(fid);
end

