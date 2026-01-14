#include <bits/stdc++.h>
using namespace std;

vector<vector<int>> tranpose(vector<vector<int>> &A){
    int rows = A[0].size();
    int cols = A.size();

    vector<vector<int>> T(rows, vector<int>(cols));

    for (int i = 0; i < rows; i++){
        for (int j = 0; j < cols; j++){
            T[i][j] = A[j][i];
        }
    }

    return T;
}


void printMat(vector<vector<int>> &A){
    for (int i = 0; i < (int)A.size(); i++){
        for (int j = 0; j < (int)A[0].size(); j++){
            cout << A[i][j] << ' ';
        }
        cout << '\n';
    } 
}

vector<vector<int>> matMul(vector<vector<int>> &A, vector<vector<int>> &B){
    if (A[0].size() != B.size()){
        throw runtime_error("Incompatible matrix dimensions");
    }

    vector<vector<int>> C(A.size(), vector<int>(B[0].size()));
    for (int i = 0; i < (int)A.size(); i++){
        for (int j = 0; j < (int)B[0].size(); j++){
            int sum = 0;
            for (int k = 0; k < (int)B.size(); k++){
                sum += (A[i][k] * B[k][j]);
            }
            C[i][j] = sum; 
        }
    }
    return C; 
}

vector<vector<int>> matAdd(vector<vector<int>> &A, vector<vector<int>> &B){
    if (A.size() != B.size() || (A[0].size() != B[0].size())){
        throw runtime_error("Incompatible matrix dimensions");
    }

    vector<vector<int>> C(A.size(), vector<int>(A[0].size()));

    for (int i = 0; i < (int)A.size(); i++){
        for (int j = 0; j < (int)A[0].size(); j++){
            C[i][j] = A[i][j] + B[i][j];
        }
    }

    return C;
}






int main(){
    vector<vector<int>> A = {{1, 2, 3}};
    vector<vector<int>> B = {{4, 5, 6}, {7, 8, 9}, {7, 8, 9}};
    
}   



