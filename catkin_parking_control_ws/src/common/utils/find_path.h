//
// Created by luyifan on 19-6-10.
//
#pragma once
#include <unistd.h>

#include <cstring>
#include <string>

inline size_t GetCurrentExcutableFilePathName( char* processdir,char* processname, size_t len)
{
    char* path_end = nullptr;
    if(readlink("/proc/self/exe", processdir,len) <=0)
        return -1;
    path_end = strrchr(processdir,  '/');
    if (path_end == nullptr) return -1;
    ++path_end;
    strcpy(processname, path_end);
    *path_end = '\0';
    return (size_t)(path_end - processdir);
}

inline std::string expand_catkin_ws(const std::string& path) {
    char buf1[80];
    char buf2[80];

    GetCurrentExcutableFilePathName( buf1, buf2, 80);
    std::string string_buf = buf1;

    return string_buf + "../../../" + path;
}
