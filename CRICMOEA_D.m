classdef CRICMOEA_D < ALGORITHM
% <multi> <real> <constrained>
% CRICMOEA-D: Both paths receive equal, fixed offspring budgets.

    methods
        function main(Algorithm,Problem)
            Population = Problem.Initialization();
            P1 = Population;
            P2 = Population;

            NP = Problem.N;
            N1 = NP;
            N2 = NP;
            Fitness1 = CalFitness(P1.objs,P1.cons);

            while Algorithm.NotTerminated(P1,P2)
                OldP1 = P1;
                OldP2 = P2;
                OldFitness1 = Fitness1;
                p = 0.1;

                [r0,r1,r2] = ExpandedParentIndices_D(NP,N1);
                [~,Idx] = sort(OldFitness1,'ascend');
                pNP = max(round(p*NP),2);
                pNP = min(pNP,NP);
                PbestPool = OldP1(Idx(1:pNP));

                Pop1 = OldP2(r0);
                Pop2 = PbestPool(randi(pNP,1,N1));
                Pop3 = OldP1(r1);
                Pop4 = OldP2(r2);
                Offspring1 = OperatorDE_pbest_1(Problem,Pop1,Pop2,Pop3,Pop4);

                [~,r1,r2] = ExpandedParentIndices_D(NP,N2);
                Pop1 = SelectAuxiliaryEliteBase(OldP2,N2,p);
                Pop2 = OldP2(r1);
                Pop3 = OldP2(r2);
                Offspring2 = OperatorDE_rand_1(Problem,Pop1,Pop2,Pop3);

                [P1,~,Fitness1] = Main_task_EnvironmentalSelection( ...
                    [OldP1,OldP2,Offspring1,Offspring2],NP,true);
                P2 = ACR_ES([OldP2,Offspring2],NP);

                % Fixed equal allocation for the next generation as well.
                N1 = NP;
                N2 = NP;
            end
        end
    end
end

function [r0,r1,r2] = ExpandedParentIndices_D(NP,Num)
    if Num < 1 || Num > 2*NP-1 || Num ~= round(Num)
        error('CRICMOEA_D:InvalidOffspringNumber', ...
            'Offspring number must satisfy 1 <= Num <= 2*Problem.N-1.');
    end
    expandedN = 2*NP;
    r0e = randperm(expandedN);
    [r1e,r2e] = gnR1R2R3(expandedN,r0e);
    r0 = ceil(r0e(1:Num)./2);
    r1 = ceil(r1e(1:Num)./2);
    r2 = ceil(r2e(1:Num)./2);
end
