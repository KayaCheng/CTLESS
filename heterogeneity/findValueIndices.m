function indices = findValueIndices(matrix, targetValue)
    % FINDVALUEINDICES returns the indices of elements in a matrix that match a specific value.
    %
    % INPUTS:
    %   matrix      - The input matrix (can be 2D or 3D)
    %   targetValue - The value to find in the matrix
    %
    % OUTPUT:
    %   indices - An Nx3 array containing the row, column, and depth indices of matching elements (for 3D matrices)
    %             If the matrix is 2D, the output will be Nx2 (row, column indices)

    % Find linear indices of elements that match the target value
    linearIndices = find(matrix == targetValue);
    
    % Convert linear indices to subscript indices (row, col, depth for 3D matrices)
    [rows, cols, depths] = ind2sub(size(matrix), linearIndices);
    
    % Store the indices in an output array
    if ndims(matrix) == 3  % If the matrix is 3D
        indices = [rows, cols, depths];
    else  % If the matrix is 2D
        indices = [rows, cols];
    end
end