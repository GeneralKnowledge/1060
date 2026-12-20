// perft check for chess_mini.h (move generator of the self-play driver): six standard positions.
// build: gcc -O2 -o perft pascal/perft.c
#include "chess_mini.h"
#include <time.h>
int main(int c, char **v){ struct {const char*f; int d; unsigned long long n;} t[]={
 {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",5,4865609ULL},
 {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",4,4085603ULL},
 {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",5,674624ULL},
 {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",4,422333ULL},
 {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",4,2103487ULL},
 {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",4,3894594ULL}};
 int bad=0; for(int i=0;i<6;i++){cm_board b; cm_from_fen(&b,t[i].f); clock_t a=clock(); unsigned long long n=cm_perft(&b,t[i].d);
 printf("%s d%d %llu %s (%.2fs)\n",t[i].f,t[i].d,n,n==t[i].n?"OK":"FAIL",(double)(clock()-a)/CLOCKS_PER_SEC); bad+=n!=t[i].n;} return bad;}
