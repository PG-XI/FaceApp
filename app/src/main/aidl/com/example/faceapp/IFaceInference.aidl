package com.example.faceapp;

import com.example.faceapp.FaceResult;

interface IFaceInference {
    FaceResult analyze(in byte[] face112, in byte[] live80, long requestId, long captureTs, long sendTs);
    void crashForDemo();
}
