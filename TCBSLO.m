%new
function [Leeches_best_pos,Leeches_best_score,Convergence_curve]=TCBSLO(SearchAgents_no,Max_iter,lb,ub,dim,fobj)
    % 初始化
    Leeches_best_pos = zeros(1,dim);
    Leeches_best_score = inf; 
    Leeches_Positions = lhsinit(SearchAgents_no,dim,ub,lb); % 拉丁超立方采样初始化
    Convergence_curve = zeros(1,Max_iter);
    fitness = zeros(1,SearchAgents_no);
    
    % 参数初始化
    t = 0; 
    m = 0.8; 
    a = 0.97; 
    b = 0.001;
    t1 = 20; 
    t2 = 20;
    %
    %
    %
    %
    %
    % 精英存档初始化
    %elite_archive = [];
    %
    archive_size = 5;
    elite_archive = zeros(archive_size, dim);  % 预分配空间
    elite_archive_fitness = inf(1, archive_size);  % 跟踪存档中个体的适应度3
    %
    %
    %
    %
    % 主循环
    while t < Max_iter
       %%%%%%%
       
       
       % 阶段识别 (0-30%, 30-70%, 70-100%)
        phase = 1 + (t >= 0.3*Max_iter) + (t >= 0.7*Max_iter);
       
        
        
        
        
        % 自适应参数调整
        a = 0.97 - (0.97-0.5)*(t/Max_iter)^2; % 非线性递减
        m = 0.8 - (0.8-0.3)*sin(pi*t/(2*Max_iter)); % 正弦调整
        
        % 种群划分
        N1 = floor((m+(1-m)*(t/Max_iter)^3)*SearchAgents_no); % 立方调整
        
        % 计算适应度
        for i = 1:SearchAgents_no
            % 边界处理
            Leeches_Positions(i,:) = min(max(Leeches_Positions(i,:), lb), ub);
            fitness(i) = fobj(Leeches_Positions(i,:));
            
            % 更新最优
            if fitness(i) < Leeches_best_score
                Leeches_best_score = fitness(i);
                Leeches_best_pos = Leeches_Positions(i,:);
                
                % 更新精英存档
                if size(elite_archive,1) < archive_size
                    %elite_archive = [elite_archive; Leeches_Positions(i,:)];
                else
                    [~, worst_idx] = max(arrayfun(@(x) fobj(elite_archive(x,:)), 1:size(elite_archive,1)));
                    elite_archive(worst_idx,:) = Leeches_Positions(i,:);
                end
                
            end
        end
        
        Prey_Position = Leeches_best_pos;
        
        % 重跟踪策略增强
        if t > t1 && mod(t, t2) == 0
            [~, sorted_idx] = sort(fitness);
            worst_num = ceil(0.2*SearchAgents_no);
            for i = 1:worst_num
                idx = sorted_idx(end-i+1);
                if rand() < 0.7
                    % 基于精英存档的重初始化
                    if ~isempty(elite_archive) && rand() < 0.5
                        base = elite_archive(randi(size(elite_archive,1)), :);
                        Leeches_Positions(idx,:) = base + 0.1*(ub-lb).*randn(1,dim);
                    else
                        Leeches_Positions(idx,:) = rand(1,dim).*(ub-lb)+lb;
                    end
                end
            end
        end
        
        % 运动参数自适应
        if phase == 1
            s = 8 - 6*(t/(0.3*Max_iter)); % 探索阶段较大步长
        elseif phase == 2
            s = 2 + 4*(1 - (t-0.3*Max_iter)/(0.4*Max_iter)); % 过渡阶段
        else
            s = 2 - 1.8*((t-0.7*Max_iter)/(0.3*Max_iter)); % 开发阶段较小步长
        end
        
        beta = -0.5*(t/Max_iter)^6 + (t/Max_iter)^4 + 1.5;
        LV = 0.5*levy(SearchAgents_no,dim,beta);
        
        % 生成随机索引
        k = randi([1, dim], SearchAgents_no, dim);
        k2 = randi([1, SearchAgents_no], SearchAgents_no, dim);
        
        % 定向水蛭策略 (增强版)
        for i = 1:N1
            for j = 1:dim
                r1 = 2*rand()-1;
                r2 = 2*rand()-1;
                r3 = 2*rand()-1;
                PD = s*(1-(t/Max_iter))*r1;
                
                if abs(PD) >= 1 % 探索阶段
                    b = 0.001;
                    W1 = (1-(t/Max_iter)^2)*b*LV(i,j); % 非线性权重
                    
                    % 多策略探索
                    if rand() < 0.7
                        % 基于最优个体的引导探索
                        L1 = r2*abs(Prey_Position(j)-Leeches_Positions(i,j))*PD*(1-k2(i,j)/SearchAgents_no);
                        if rand() < a
                            Leeches_Positions(i,j) = Leeches_Positions(i,j) + W1*Leeches_Positions(i,j) - L1;
                        else
                            Leeches_Positions(i,j) = Leeches_Positions(i,j) + W1*Leeches_Positions(i,k(i,j)) - L1;
                        end
                    else
                        % 基于精英存档的交叉探索
                        if ~isempty(elite_archive)
                            elite = elite_archive(randi(size(elite_archive,1)), :);
                            Leeches_Positions(i,j) = elite(j) + 0.1*(ub(j)-lb(j))*randn();
                           
                        end
                    end
                else % 开发阶段
                    if phase == 3
                        b = 0.00001;
                        W1 = (1-t/Max_iter)^3*b*LV(i,j); % 立方递减
                        
                        % 拟牛顿法局部搜索 (后期阶段)
                        if rand() < 0.3 && t > 0.8*Max_iter
                            delta = 1e-6;
                            x_temp = Leeches_Positions(i,:);
                            x_temp(j) = x_temp(j) + delta;
                            grad = (fobj(x_temp) - fitness(i))/delta;
                            Leeches_Positions(i,j) = Leeches_Positions(i,j) - 0.01*grad;
                        else
                            % 常规开发策略
                            L3 = abs(Prey_Position(j)-Leeches_Positions(i,j))*PD*(1-r3*k2(i,j)/SearchAgents_no);
                            if rand() < a
                                Leeches_Positions(i,j) = Prey_Position(j) + W1*Prey_Position(j) - L3;
                            else
                                Leeches_Positions(i,j) = Prey_Position(j) + W1*Prey_Position(j) + L3;
                            end
                        end
                    end
                end
            end
        end
        
        % 无方向水蛭策略 (改进版)
        for i = (N1+1):SearchAgents_no
            if phase == 1 % 探索阶段加强随机性
                if rand() < 0.7
                    Leeches_Positions(i,:) = rand(1,dim).*(ub-lb)+lb;
                else
                    for j = 1:dim
                        if min(lb) >= 0
                            LV(i,j) = abs(LV(i,j));
                        end
                        if rand() > 0.5
                            Leeches_Positions(i,j) = (t/Max_iter)*LV(i,j)*Leeches_Positions(i,j)*abs(Prey_Position(j)-Leeches_Positions(i,j));
                        else
                            Leeches_Positions(i,j) = (t/Max_iter)*LV(i,j)*Prey_Position(j)*abs(Prey_Position(j)-Leeches_Positions(i,j));
                        end
                    end
                end
            else % 后期阶段增加局部搜索
                for j = 1:dim
                    sigma = 0.1*(ub(j)-lb(j))*(1-t/Max_iter);
                    Leeches_Positions(i,j) = Leeches_Positions(i,j) + sigma*randn();
                end
            end
        end
        
        % 混合差分进化操作 (自适应参数)
        CR = 0.9 - 0.5*(t/Max_iter)^2; % 非线性递减
        F = 0.5 + 0.3*cos(pi*t/Max_iter); % 振荡变化
        
        for i = 1:SearchAgents_no
            % 选择不同的个体
            candidates = setdiff(1:SearchAgents_no, i);
            r = candidates(randperm(length(candidates),3));
            
            jrand = randi(dim);
            trial = Leeches_Positions(i,:);
            for j = 1:dim
                if rand() < CR || j == jrand
                    trial(j) = Leeches_Positions(r(1),j) + F*(Leeches_Positions(r(2),j) - Leeches_Positions(r(3),j));
                end
            end
            
            % 边界处理
            trial = min(max(trial, lb), ub);
            trial_fitness = fobj(trial);
            
            % 贪婪选择
            if trial_fitness < fitness(i)
                Leeches_Positions(i,:) = trial;
                fitness(i) = trial_fitness;
                if trial_fitness < Leeches_best_score
                    Leeches_best_score = trial_fitness;
                    Leeches_best_pos = trial;
                end
            end
        end
        
        % 周期性重启策略
        if mod(t, 100) == 0
            [~, sorted_idx] = sort(fitness);
            for i = ceil(SearchAgents_no*0.7):SearchAgents_no
                idx = sorted_idx(i);
                if rand() < 0.5
                    Leeches_Positions(idx,:) = rand(1,dim).*(ub-lb)+lb;
                else
                    base = elite_archive(randi(size(elite_archive,1)), :);
                    Leeches_Positions(idx,:) = base + 0.2*(ub-lb).*randn(1,dim);
                end
            end
        end
        
        t = t + 1;
        Convergence_curve(t) = Leeches_best_score;
    end
function [z] = levy(n,m,beta) %定义levy随机游走策略函数

    num = gamma(1+beta)*sin(pi*beta/2); % used for Numerator 
    
    den = gamma((1+beta)/2)*beta*2^((beta-1)/2); % used for Denominator

    sigma_u = (num/den)^(1/beta);% Standard deviation

    u = random('Normal',0,sigma_u,n,m); 
    
    v = random('Normal',0,1,n,m);

    z =u./(abs(v).^(1/beta));

end
end