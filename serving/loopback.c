/* Restrict TCP binds in the single-node model server process tree (including native torch/NCCL children)
 * to IPv4 loopback. Preserve Unix-domain IPC, UDP, and outbound connections. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <netinet/in.h>
#include <string.h>
#include <sys/socket.h>

typedef int (*bind_fn)(int,const struct sockaddr *,socklen_t);
typedef int (*listen_fn)(int,int);

static int stream(int fd) {
    int type=0; socklen_t size=sizeof(type);
    return !getsockopt(fd,SOL_SOCKET,SO_TYPE,&type,&size) && type==SOCK_STREAM;
}
int bind(int fd,const struct sockaddr *address,socklen_t n) {
    bind_fn real=(bind_fn)dlsym(RTLD_NEXT,"bind");
    if (!real) { errno=ENOSYS; return -1; }
    if (address && stream(fd)) {
        if (address->sa_family==AF_INET && n>=sizeof(struct sockaddr_in)) {
            struct sockaddr_in s; memcpy(&s,address,sizeof(s));
            s.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
            return real(fd,(const struct sockaddr *)&s,sizeof(s));
        }
        if (address->sa_family==AF_INET6 && n>=sizeof(struct sockaddr_in6)) {
            /* c10d prefers IPv6 sockets while its local rendezvous connects to 127.0.0.1. */
            struct sockaddr_in6 s; memcpy(&s,address,sizeof(s));
            int zero=0; if(setsockopt(fd,IPPROTO_IPV6,IPV6_V6ONLY,&zero,sizeof(zero))<0) return -1;
            s.sin6_scope_id=0; s.sin6_flowinfo=0;
            if(inet_pton(AF_INET6,"::ffff:127.0.0.1",&s.sin6_addr)!=1) {errno=EINVAL;return -1;}
            return real(fd,(const struct sockaddr *)&s,sizeof(s));
        }
    }
    return real(fd,address,n);
}
int listen(int fd,int backlog) {
    listen_fn real=(listen_fn)dlsym(RTLD_NEXT,"listen");
    if (!real) {errno=ENOSYS; return -1;}
    struct sockaddr_storage s={0}; socklen_t n=sizeof(s);
    if (stream(fd)&&getsockname(fd,(struct sockaddr *)&s,&n)==0 &&
        ((s.ss_family==AF_INET && !((struct sockaddr_in *)&s)->sin_port)||
         (s.ss_family==AF_INET6 && !((struct sockaddr_in6 *)&s)->sin6_port))) {
        if (bind(fd,(const struct sockaddr *)&s,n)<0) return -1;
    }
    return real(fd,backlog);
}
